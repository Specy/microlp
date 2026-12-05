# microlp Architecture

This document explains how the solver works: how a problem flows from the public API
through the simplex engine and the branch & bound search, why the pieces are shaped the
way they are, and where to plug in improvements. It is written to be sufficient on its
own — a person (or an agent) who has read this should be able to navigate the codebase,
predict its behavior, and extend it safely.

---

## 1. The big picture

microlp solves **linear programs** (LP: continuous variables, linear constraints, linear
objective) and **mixed-integer linear programs** (MILP: same, but some variables must take
integer values). It is organized as two layers with a deliberately narrow interface between
them:

```mermaid
graph TD
    subgraph API["Public API (crate root)"]
        P[problem.rs: Problem] -->|solve / solve_with| S[solution.rs: Solution]
        O[outcome.rs: SolveOutcome<br/>expr.rs / error.rs]
    end
    subgraph MIP["MIP layer (src/mip/)"]
        D[driver: mod.rs<br/>lifecycle, entry points] --> SE[search.rs<br/>nodes, branching, loop]
        D --> ST[state.rs<br/>MipState]
        D --> O2[options.rs<br/>public option types]
        SE --> B[branching/<br/>pseudocosts]
        SE --> N[node.rs<br/>plain-data tree nodes]
        SE --> PR[params.rs<br/>internal constants]
    end
    subgraph LP["LP engine (src/solver/)"]
        SV[mod.rs: Solver<br/>bounded-variable simplex] --> TOL[tolerances.rs<br/>the tolerance model]
        SV --> SC[scaling.rs<br/>row/column scaling, seeding]
        SV --> BA[basis.rs<br/>BasisSolver, pivots]
        SV --> LU[lu/: LU factorization]
        SV --> SP[sparse/ · ordering/]
    end
    P --> D
    D -->|one persistent instance| SV
    S -->|LP: live solver<br/>MILP: plain values + MipState| D
```

Three principles shape everything:

1. **One persistent LP solver per search.** The branch & bound tree never clones the solver
   and never grows the LP. Branching is expressed purely as *variable bound changes* on the
   single `Solver` instance, and tree nodes are plain data that describe how to reconstruct
   a state on that instance.
2. **No unfinished node LP is consulted.** A deadline is observed between completed simplex
   pivots and may stop a solve before optimality. The driver pushes that node back
   **unsolved** and makes no bound, candidate, or branch decision from the unfinished state.
   The next visit rebuilds the node from its own data. Node budgets and global search
   decisions are applied between node LP solves.
3. **Loud failures over silent wrong answers.** Child-LP errors are never conflated with
   infeasibility; numerical failures either recover through a documented valve or propagate
   as errors; candidate solutions are re-validated before being accepted. Where the code
   cannot do something properly it panics with a message rather than approximating.

### Module map

| File | Responsibility |
|---|---|
| `src/lib.rs` | Crate root: the module wiring and the `pub use` re-exports that define the public API's paths; every public item lives in a sibling module. |
| `src/problem.rs` | `Problem`, `VarDomain`, and the solve entry points. Owns solve/edit timing and the pure-LP model-to-engine seam in `Problem::solve_with` (presolve, then `Solver::try_new`). |
| `src/solution.rs`, `src/outcome.rs` | `Solution` (a validated assignment, its read-out and its post-solve edits) and `SolveOutcome` / `InterruptedSolve` (what a call returns and how it is resumed). |
| `src/expr.rs`, `src/error.rs` | The model vocabulary (`OptimizationDirection`, `Variable`, `LinearExpr`, `ComparisonOp`) and the `Error` type. |
| `src/range.rs` | The recommended coefficient range: the spread of each row and column as written, which the loud errors of a solve, a resume or an edit name (§7.7). |
| `src/presolve/` | Presolve's exact reductions: redundant-row elimination, and in MIP mode integer bound rounding and tightening, integer fixings (forcing and singleton rows, dual fixing) with substitution, and binary coefficient tightening; a continuous variable keeps its bounds. All on the original variable indices, so there is no postsolve (§2, §7.4). `mod.rs` holds the contract and the entry point, `work.rs` the reduction passes, `model.rs` the data and the row arithmetic node propagation shares (§5.2a), `params.rs` the constants. |
| `src/solver/` | The simplex engine. `mod.rs` is `Solver` itself (bounded-variable primal/dual simplex, basis management, and the small contract surface the MIP layer uses); `tolerances.rs` the tolerance model; `scaling.rs` the scaled representation and the starting vertex; `basis.rs` the basis inverse and the pivot descriptions; `costs.rs` the dual simplex's working costs and `bounds.rs` the primal simplex's working bounds; `cycling.rs` the cycling and stall detection of both; `proof.rs` the infeasibility proof and its last resorts (§3, §7.3). |
| `src/lu/`, `src/sparse/`, `src/ordering/` | LU factorization with eta-file updates, sparse containers, and the column ordering of the factorization (`order_simple`: the sparsest columns first, from the bucket queue in `ordering/cols_queue.rs`; `order_ranked`: that order sorted by a rank, for a basis repair's second factorization, §7.8). |
| `src/mip/mod.rs` | The branch & bound lifecycle: building a search from a `Problem`, starting / resuming / re-editing it, bound and gap accounting, and validating a candidate against the user's original rows. |
| `src/mip/search.rs` | The search itself: node visits, warm starts, branching, pruning, and the outer search loop. |
| `src/mip/state.rs` | `MipState` (the complete, resumable search state) and `MipRun`. |
| `src/mip/options.rs` | The public option and report types: `SolveOptions`, `ResumeOptions`, `Tolerances`, `Stats`, `SolutionStatus`, `TerminationReason`. |
| `src/mip/node.rs` | `Node` (plain-data tree node), `BoundChanges` (a node's bound changes, layered over its parent's and shared along the tree), and `OpenNodes` (push-order list + bound index). |
| `src/mip/sos.rs` | Special ordered sets (`SosSet`, SOS1/SOS2 satisfaction, most-violated selection, Beale–Tomlin splits, §5.5b). |
| `src/mip/lattice.rs` | `ObjectiveLattice`: the values the objective takes at integral points where it lies on a lattice, and the integral bound pruning rounds a node's bound up to (§5.5). |
| `src/mip/propagate.rs` | Node propagation: the bounds a node's rows imply under its bounds, read before its LP is solved (§5.2a). |
| `src/mip/reduced_costs.rs` | Reduced-cost tightening: the values of its integer vars that a node's optimum and the incumbent rule out for its children (§5.5a). |
| `src/mip/branching/` | Integrality checks and branch-variable selection (pseudocosts). |
| `src/mip/params.rs` | Named, documented internal constants (see §7). |
| `tests/suite/` | The problem-based correctness suite (see §9) — the safety net for all of this. |

---

## 2. Problem representation

`Problem` stores the model in original user terms: objective coefficients, per-variable
bounds and domains (`Real`, `Integer`, `Boolean`), constraint rows, and special ordered sets
(`sos`, §5.5b).

These normalizations happen at the boundary and hold everywhere inside:

- **Internal objective space is always MINIMIZE.** `Maximize` problems negate their
  objective coefficients at variable-creation time (`internal_add_var`), and the sign is
  flipped back exactly once per read (`Solution::objective`, user-facing `Stats.best_bound`).
  Everything inside the driver — incumbents, bounds, pruning, gaps — is minimize-space.
  When editing driver code, never reason about direction; it does not exist there.
- **A bound of magnitude 2^52 or more on its side of infinity is infinite.** When a var is
  added (`internal_add_var`), `entry_bounds` turns a lower bound at or below
  `-INFINITE_BOUND` (`-2^52`) into `-∞` and an upper bound at or above `2^52` into `+∞`, and
  `Problem` stores the converted bounds, which presolve, the engine, the MIP's base problem,
  the post-edit incumbent prefilter and `Solution::fix_var`'s check all read (bounds that
  presolve derives are left as they are). So `f64::MAX` and `i64::MAX` behave as
  `f64::INFINITY` everywhere, and no check refuses an answer beyond such a bound. Each side is
  judged on its own (`x ∈ [5e15, f64::MAX]` is `x ≥ 5e15`: a value beyond the threshold is
  data, which the solve may report and `fix_var` fix a var at), and a range that is a point
  or empty keeps its bounds as written, so a var fixed beyond the threshold stays fixed and
  an empty range stays infeasible. The threshold is 2^52 because a row beside a var at a
  bound `B` with a coefficient `a` is held only to about `1e-14 |a| B` (§7.1), tens of units at
  2^52 when `|a|` is near one, so a larger bound written for infinity changes the answer once
  a var sits at it. The price: a bound of 2^52 or more meant as a bound is none (`max x` with
  `x ≤ 5e15` is `Unbounded`), even where small coefficients would let the rows resolve it.
  Both sides are pinned in `src/tests/regressions.rs`. A row's right-hand side is not cut
  off: it is used as given, so the same `x ≤ 5e15` written as a row binds. The exception is
  a blocker the refinement cannot resolve: the primal ratio test takes the threshold for the
  end of a ray too, so an exactly bounded model whose only blocker is such an entry, binding
  beyond the threshold, is answered `Unbounded` (§7.7). That horizon is `2^52` in the units
  of the var that enters, so it depends on which var does.
- **Invalid input is refused where it enters.** Every number must be finite, but a bound or a
  right-hand side may be infinite on the side it leaves open. `Problem::solve_with` refuses,
  with `InvalidOperation` and before presolve and the engine, the first number of the model
  that breaks this (`Problem::validate`): an objective or constraint coefficient that is NaN
  or infinite, a NaN bound or right-hand side, a lower bound of `+∞`, an upper bound of `−∞`,
  a right-hand side infinite on the side its row bounds (`−∞` on `≤`, `+∞` on `≥`, either on
  `=`), and any special ordered set with a non-finite weight, an infinite member bound, or a
  repeated SOS2 weight (`Problem::check_sos`); then a warm-start hint that names a var outside
  the problem or gives a value that is not finite (`Problem::validate_hint`).
  `Solution::add_constraint` refuses such a row (`check_row`) and a malformed one,
  `Solution::fix_var` a value that is not finite. The message names the value as given
  (`entry_bounds` leaves every refused variable bound as written; `check_sos` reads bounds
  after `entry_bounds`, so bounds at or beyond `±2^52` appear as `±inf`).
  So the input holds no NaN, and an infinite bound or right-hand side means no bound or no
  constraint on that side. Arithmetic on magnitudes far outside the recommended range can
  still overflow `f64`: that is caught where rows and bounds enter the engine (`prepare_row`,
  `Solver::set_var_bounds`) and reported as `InternalError`, never as `Infeasible`, while
  presolve gives back as written a row whose rewrite overflows (§7.4). The bounds at
  presolve's entry and in `Solver::try_new` are valid by construction, which a debug
  assertion checks.
- **Every constraint row gets a slack variable.** A row `a·x ≤ b` becomes `a·x + s = b`
  with `s ∈ [0, +∞)`; `≥` gives `s ∈ (−∞, 0]`; `=` gives `s ∈ [0,0]`. So the `Solver`'s
  variable universe is `num_vars` *structural* variables followed by one slack per row
  ("total vars"), and every constraint is an equality against the basis matrix. A row's
  original sense is recoverable from its slack's bounds — `Solver::first_violated_row`
  exploits exactly this.
- **The matrix is scaled by powers of two, rows and columns.** Before the simplex engine
  sees a model, `column_scales` derives a power-of-two factor per structural column: the
  rounded geometric mean of the column's extreme coefficients, iterated against row factors,
  skipped entirely when every coefficient already lies within `[1/8, 8]`, and never applied
  to a fixed column. The factors are limited only by the range of `f64`, since the engine
  takes any finite coefficient and a capped factor can leave a row too wide for the stable
  pivots of its genuine entries (see `column_scales`). Each row is then equilibrated so that
  its largest coefficient of a var that can move lies in `[1, 2)`. The engine works on
  `x'_j = x_j / s_j`; powers of two mean no datum is rounded, integrality of `s_j x'_j` is
  exact, and a bound change in user units maps to exactly one internal bound. Everything that
  crosses the `Solver` boundary — values, bounds, the objective, the row checks — is
  converted, so the MIP layer and the public API only ever see user units. A coefficient
  that is tiny only because its row or column is written in awkward units thereby becomes of
  order one, which is what makes the pivot tolerances below meaningful.

- **Presolve runs before the engine sees the model** (`src/presolve/`, on by default,
  `SolveOptions::presolve`). It never changes the variable set: a variable it removes is
  fixed by `lo == hi` bounds (the engine prices such vars out natively) and its value is
  substituted out of every row for presolve's own deductions; rows may be dropped or
  rewritten freely because nothing outside the `Solver` addresses them by index. That is
  what makes a postsolve layer unnecessary — solution read-out, resume, warm starts and
  post-solve edits all work off original indices, and the MIP search's root bounds are the
  presolved bounds. The one reader of rows by index, a pure LP's duals (§6), goes through
  `Solver::user_rows`, filled from presolve's `kept_rows` (`Solver::set_presolved_rows`);
  a validation row the engine takes over keeps its input index. In LP mode presolve only
  drops rows the bounds imply, and zero is an optimal dual for such a row. Surviving rows
  are emitted as the user wrote them, fixed terms included (a row keeps the tolerance of
  its full magnitude only with them in it); only a row whose coefficients were rewritten
  is rebuilt, and the rows presolve dropped or rewrote go to the engine as written, for the
  checks at the boundary (§3.1). The reductions are exact; what they keep is §7.4. When
  presolve finds the model infeasible, or reduces nothing, the solve goes on with the model
  as written (`presolve::reduced_model`, logged at debug level).

`prepare_row` is the single row-normalization contract used by both `Solver::try_new` and
incremental `Solver::add_constraint`. It settles the rows whose data alone decide them
(`trivial_row_verdict`, which presolve applies too: an empty row is held to the contract at
activity zero, and an infinite right-hand side, which lies on the side the row leaves open,
is no constraint), computes the power-of-two scale, scales coefficients and the
right-hand side together, and derives slack bounds. A right-hand side that is NaN or
infinite on the side the row bounds, or a coefficient its scaling makes infinite (a row
added with columns scaled for the rows before it, a fixed var's term beside tiny ones), is
an `InternalError`.
The two callers still own their genuinely different work: initial matrix/basis construction
versus extending a live matrix and repairing the current basis.

---

## 3. The LP engine (`src/solver/`)

The simplex core is the minilp lineage: a **bounded-variable
revised simplex** with both primal and dual iterations, steepest-edge pricing, the Harris
two-pass ratio test for numerical stability (in the dual simplex, a bound-flipping ratio
test in Harris groups: a boxed var the dual step passes is moved to its other bound instead
of entering), and an LU-factorized basis updated by eta matrices (refactorized when the eta
file outgrows the factors).

Both methods carry an anti-degeneracy package (details and constants in §7.8). A dual phase
works on *working costs* (`src/solver/costs.rs`): the costs in force, with its starting dual
infeasibilities corrected and an entering var's cost shifted wherever the dual step would
otherwise run backwards. A primal phase works on *working bounds* (`src/solver/bounds.rs`):
the true bounds, shifted wherever a basic var ends outside them beyond its tolerance. The
first phase of a re-solve, phase 1 (a dual phase on the artificial objective) again where
its values fail the verification, and the primal phase after phase 1 (the real
optimization) also perturb them at the start unless they start near optimal; every other
phase cleans up after the one before it, unperturbed. A phase restores the true costs or
bounds when it ends; `run_phases` verifies the result, and the next phase removes the
infeasibility that uncovers. A vertex hash makes a basis change
that keeps returning to visited vertices taboo, and a stall bound ends a phase whose
objective does not move (`src/solver/cycling.rs`); both end in a loud error, never a hang.

A basis the factorization finds singular is repaired wherever it is factorized: each
dependent column is replaced by the slack of a row no pivot took, whose unit column completes
the factors (`src/lu/`); where that column is a var's with an infinite bound, a second
factorization can pick another of the dependency, with both bounds finite (§7.8). The
dependent var leaves the basis at its working bound nearest its value (0 if free), and the
values and reduced costs are recomputed. Within a phase, the change back is taboo (§7.8),
unless the step whose refactorization found the basis singular moved its row.

The dual simplex returns `Infeasible` only on a proof (`src/solver/proof.rs`): a certificate
summed from the model's data that leaves a gap beyond the room the engine can give its
terms, the violated row's basic var its tolerance and every other term the room by which its
bound can be widened. A row that no var can repair and whose certificate proves nothing is
made taboo; when only such rows are left, its last resorts are a pivot on a genuine entry
below the pivot tolerance, then widening the bounds of the vars that can help by that room
for the rest of the solve, then one solve from the slack basis, before a loud error (§7.3).

State you need to know when reading it:

- `basic_vars[row]` — which variable is basic in each row; `basic_var_vals` their values,
  `basic_var_mins`/`basic_var_maxs` their bounds (during a primal phase, the working bounds of
  `bounds.rs`).
- `nb_vars[col]` / `nb_var_vals` / `nb_var_states{at_min, at_max}` — non-basic variables
  sit exactly at one of their (working) bounds (or at 0 if free), and the state names that
  bound, never a tolerance test: a var whose range is narrower than its tolerance is at one
  bound and can move to the other. A var past a bound (it left the basis where it sat,
  within its tolerance, §7.2) is at that bound, and one between its bounds (where a bound
  change left it) at neither. The bounds are those in force: the model's, or one the
  widening of §7.3 moved by the var's tolerance for the rest of the solve, which the
  boundary's checks and the edits never see.
- `is_primal_feasible` — whether the values meet the bounds: a round runs the dual simplex
  where it is false, then verifies the values and the reduced costs recomputed from the
  multipliers, and runs the primal simplex where those are dual infeasible. No flag tracks
  dual feasibility: the rounds decide on the recomputed reduced costs. `initial_solve` =
  restore primal feasibility (dual simplex, phase 1 on the artificial objective from a start
  neither primal nor dual feasible) then optimize (primal simplex).
- `cur_obj_val`, `nb_var_obj_coeffs` (reduced costs), `lp_iterations` (cumulative pivot
  counter for stats).

### 3.1 The contract surface the MIP layer relies on

The engine exposes a small contract surface; everything the B&B does goes through these.

**`set_var_bounds(var, min, max) -> Result<(), Error>`** — change a variable's bounds in
place. Basic variable: update the row's bound mirrors, flag primal-infeasible if its value
fell outside. Non-basic variable: move it to the new bound its state names (a var that was
fixed goes to the bound at which its reduced cost is dual feasible, and one between its
bounds stays where it is if they still hold it), and propagate the delta into the basic
values through the variable's column. Crossing bounds (`min > max`) return
`Err(Infeasible)`, and a bound that is NaN or, in the engine's scaled units, a lower bound
of `+∞` or an upper bound of `−∞` returns `Err(InternalError)`, both with state untouched.
Infinite bounds on their open side remain valid. It does **not** run simplex — callers
decide when to reoptimize.

*Why this is the branching primitive:* tightening a bound leaves every reduced cost
untouched, so the current basis stays **dual feasible** — re-solving is a short dual-simplex
run warm-started from the parent's optimal basis, typically a handful of pivots. This is the
single biggest performance lever in the design (see §10).

**`reoptimize() -> Result<StopReason, Error>`** — the re-solve entry: dual simplex if primal
feasibility is broken, then (only if needed, e.g. after loosening bounds or a basis load
with drift) recompute reduced costs and run primal simplex. Returns `StopReason::Limit` if
the deadline fires mid-run — leaving the honest feasibility flags so a later call continues
where it left off.

**`set_rhs(user_row, rhs)` / `set_obj_coeff(var, coeff)` -> `Result<StopReason, Error>`** —
the pure-LP warm edits, in user units (the cost in minimize space), each followed by a
re-solve from the current basis. A right-hand side does not enter the reduced costs, so the
basis stays dual feasible and the re-solve is a dual simplex run, as after a bound change:
the row keeps its row factor, its scaled right-hand side is replaced and the basic values are
recomputed first (a dual phase starts from them as they stand). Where the row lives decides
the rest (§3.2). A cost does not enter the values, so the basis stays primal feasible:
`phase_rounds` recomputes the reduced costs from the multipliers and the primal simplex
prices them. The B&B never calls them: a MILP edit re-solves from its base problem (§5.8).

**`snapshot_basis() / load_basis(&Basis)`** — a `Basis` is one status per total variable:
`Basic | AtLower | AtUpper | Free` (~1 byte each). That is the *entire* warm-start state a
tree node needs. `load_basis` rebuilds everything from statuses + **current** bounds:
non-basic values from their status's bound, basic values and reduced costs recomputed from
scratch, LU refactorized, feasibility flags recomputed honestly. Two contracts matter:

- *Statuses are interpreted against the current bounds.* A status pointing at a bound that
  has since moved is remapped (nearest finite bound, else 0) rather than rejected — B&B
  jumps load a parent basis **after** applying different bounds, so this is load-bearing
  by design, not sloppiness.
- *A singular basis loads repaired* (§3): a dependent var leaves at the value the slack basis
  gives a non-basic var (the lower bound if finite, else the upper, else 0). `load_basis`
  fails only on a basis of the wrong shape, a bug, and leaves the state untouched then.

`load_basis_with_bounds(&Basis, bounds)` is `set_var_bounds` on each `(var, min, max)` and
then `load_basis`, without the step of `set_var_bounds` that moves the vertex, which the
load replaces whole. It refuses what either refuses, with the state untouched.

**`reported_values()`** — the verified point in user units, as the engine computed it: what
every read-out and every candidate is. Nothing is snapped: a fixed var's value is within its
bound tolerance of its value (a fixed integer var's on it, §7.2), an integer var's within the
search's `int_tol` of an integer.

**`first_violated_row(values)` / `first_violated_bound(values)` / `objective_of(values)`** —
evaluate an explicit structural-variable vector (user units) against the stored rows (sense
recovered from slack bounds) and bounds within the **absolute** user tolerance floored at
the round-off of the row or bound (`row_tolerance`, through `outside`), and compute its
objective. A value or row activity that is not finite violates every bound and row. These
are the contract check, applied by the incumbent guard (§5.4) and the pure-LP path
(`SolveOutcome::from_lp_stop`, on every solve, edit and resume). A row is summed in
compensated arithmetic (`implied_slack`: products exact, the sum to about an ulp of the
result), so the verdict does not depend on the order of the terms. The engine holds each
row to the contract less the round-off of its own evaluation (§7.2), so a point it verified
passes, and the checks are independent of the current basis values.
`first_violated_row` also checks the rows presolve dropped or rewrote, as the user wrote
them (`validation_rows`, installed from `Presolved`): the engine never pivots on them, so the
answer is held to the whole model only here. An LP answer that misses one is no error: the
engine takes the row over (`hold_validation_rows`, through `add_row`) and resumes
from its basis, within the call's deadline, so a reduction presolve got wrong costs pivots,
not the answer; a MIP candidate that misses one is rejected (§5.4).

### 3.2 Where a user row lives

A row of the user's model (the problem's, in the order added, then those
`Solution::add_constraint` added) is in exactly one of two places, and every edit, read-out
and check has to know which:

- **Held by the engine**: `user_rows[i] = Some(r)`, engine row `r`. It is stored as
  `ρ_r (a · S) x' + s_r = ρ_r b` (`orig_constraints`, `orig_rhs`): the coefficients scaled by
  the column factors `S` (§7) and the row factor `ρ_r` (`row_scales`, chosen once, when the
  row enters, by `equilibration_scale`), and one slack per row. **The row's sense is its
  slack's bounds** (`slack_bounds`: `Le` → `[0, ∞)`, `Ge` → `(−∞, 0]`, `Eq` → `[0, 0]`); the
  engine never stores the comparison for its own use. `row_ops` keeps it for the edits,
  which move those bounds: `set_rhs` with an infinite right-hand side frees the slack rather
  than store an infinity, and a finite one later restores the bounds from `row_ops`.
- **Not held** (`user_rows[i] = None`): kept as written, in user units, among the
  `validation_rows` with its user index. These are the rows presolve dropped (implied by the
  emitted bounds), the rows every point satisfies (an empty row within the contract, or an
  infinite right-hand side on the open side: `prepare_row` returns `None`, and presolve drops
  them on input, both keeping them), and, in a MILP, the as-written form of a row presolve
  rewrote (that one is also held, rewritten). No pivot sees them. The boundary checks the
  answer against them (`first_violated_row`): an LP that misses one takes it over
  (`hold_validation_rows` → `add_row`, which sets `user_rows[i]`) and resumes from its basis.

So `set_rhs` on a row not held takes it over at once (`add_row`) when the new right-hand
side is finite, and only edits it in place when it is infinite. Checking the answer against
it, as for a row presolve dropped, would not be enough: a row every point satisfied can block
a ray once it has a finite right-hand side, and the primal phase returns `Unbounded` before
any answer is checked. A row presolve dropped cannot: the bounds imply it, so they
are finite in every direction that raises its activity, and no ray moves it. This is
also why `Solution::duals` reports zero for such a row (`Solver::duals` reads `user_rows`): a
dropped row is implied by the bounds, so zero is an optimal dual for it, and one taken over
is priced like any other.

---

## 4. The MIP data model (`src/mip/node.rs`, `MipState`)

```rust
// A tree node is PLAIN DATA — no solver machinery anywhere:
Node {
    bound_changes: BoundChanges,       // (var, lo, hi) per changed var, in shared layers
    basis: Basis,                      // the PARENT's optimal basis (warm start)
    lp_bound: f64,                     // parent's LP objective: a lower bound on this
                                       // node's points up to the vertex freedom (§7.1)
    lattice_bound: f64,                // lp_bound less the parent's dual slack: a lower
                                       // bound on its exactly feasible points (§5.5)
    depth, parent_id,                  // parent_id detects warm dives (§5.2)
    branch_var: Option<usize>,         // None for the root and SOS children, Some(var) for var branches
    branch_up, branch_frac,            // metadata feeding pseudocost updates (§5.6)
    fresh_layers: u8                   // lowest layers of bound_changes whose rows are unread (§5.2a)
}
```

Reconstructing any node's starting state = apply its `bound_changes` on top of the root
bounds, load its `basis`, reoptimize. That is the whole trick: because nodes carry no live
state, they are trivially storable, resumable, and cheap (a basis is `num_total_vars`
bytes).

`BoundChanges` holds the changes as layers: a node's own entries over its parent's, linked
by a shared pointer, an entry replacing the one a layer above holds for its var. The nodes
below a branching share the layers above it, so an entry is held once however many nodes
inherit it, and a child adds only what its branching changes. `flatten` reads a chain into
one entry per changed var, sorted by var, which is what `enter_node` applies and `applied`
keeps. A var changed again and again (a general integer branched at every level) leaves its
replaced entries along the chain, so `branch` makes a chain that would hold more than twice
the entries one layer would into one layer (`collapsed`). To it a node adds its own entry
and the bounds its rows imply (§5.2a), an entry per var at most, so reading a node stays
within three times its changed vars however deep it lies. The chain is made one before the
children's layers are added, so that a child's fresh layers are its lowest ones. A chain is
freed link by link, not by recursion.

The optional branch variable is a correctness distinction: the root and SOS children have no
single-variable branch and therefore must never record a pseudocost observation. Every
variable-branch child stores the variable and direction that created it.

`MipState` is the complete, resumable search:

| Field | Role |
|---|---|
| `solver` | the ONE live LP engine |
| `root_bounds`, `applied` | original bounds + which changes are currently applied to the solver (for diffing when switching nodes) |
| `propagator` | the rows and scratch bounds of node propagation (§5.2a) |
| `open: OpenNodes` | the frontier: the nodes in push order (LIFO tail = current dive) and an index of them by `lp_bound`, which names the best-bound node on jumps |
| `incumbent: Option<Incumbent>` | best validated feasible solution: its values as computed + `objective = c·x` |
| `node_seq`, `last_solved_id`, `diving` | warm-dive detection + node-selection mode |
| `pseudocosts`, `stats`, `options`, `deadline`, `direction` | search intelligence and bookkeeping |
| `objective_lattice` | the values the objective takes at integral points, where it lies on a lattice (§5.5) |
| `base: Problem`, `fixed: BTreeMap<var, val>` | the CLEAN user problem + user-level fixes — the substrate for post-solve edits (§5.8) |

`Solution` for a MILP holds `SolutionStatus`, `TerminationReason`, and this `MipState`
boxed. User reads come from its validated incumbent's values, as the engine computed them.
`InterruptedSolve` also retains the live state for resume, but exposes only its reason and
statistics. For a pure LP, `Solution` keeps the live solver (that is what makes LP
incremental editing cheap).

---

## 5. The branch & bound search (`src/mip/`)

### 5.1 Lifecycle

```mermaid
flowchart TD
    A[run: build_state — presolve, then Solver::try_new] --> L{{search_loop}}
    L --> R[initialize_root]
    R --> RS[initial_solve root relaxation]
    RS -->|Limit| I1((Interrupted<br/>resume re-enters initialize_root))
    RS -->|Infeasible| EI((Err Infeasible))
    RS -->|Unbounded| UF[resume_or_classify rebuilds<br/>zero-objective feasibility search]
    UF -->|valid feasible point| EU((Err Unbounded))
    UF -->|tree exhausted| EI
    UF -->|Limit| I1
    RS --> W[try_warm_start if configured:<br/>fix → LP-complete → validate → restore root]
    W --> C{root candidate?}
    C -->|closed| OPT((Optimal))
    C -->|needs proof| SEED[branch and seed open nodes]
    SEED --> O{open empty?}
    O -->|yes + incumbent| OPT
    O -->|yes + no incumbent| EI
    O -->|no| G{gap or deadline reached?}
    G -->|gap| GAP((Feasible / MipGap))
    G -->|deadline| I2((Interrupted<br/>frontier remains resumable))
    G -->|continue| P[pop_node: warm dive or best-bound jump]
    P --> SB{stored bounds dominated?}
    SB -->|yes: free prune| O
    SB -->|no| NB{node LP budget exhausted?}
    NB -->|yes: requeue| I2
    NB -->|no| V[visit_node]
    V --> AB[apply target bounds]
    AB -->|crossed bounds| NP[NodeVisit::Pruned]
    AB -->|valid| S[load basis if needed + solve_node_lp]
    S -->|Limit: requeue unsolved| NI[NodeVisit::Interrupted]
    S -->|Infeasible| NS[NodeVisit::Solved]
    S -->|Solved| D[pseudocost + fresh bounds dominated? + candidate/branch]
    D --> NS
    NP --> O
    NS --> COUNT[increment solved-node budget] --> O
    NI --> I2
```

### 5.2 Visiting a node: warm dives vs jumps

When a node is popped, its bounds, with those its rows imply under them (§5.2a), replace
`applied`: a var of `applied` the node has no entry for is reset to its root bounds, and every entry of the node is set, also one already in
force, which drops any widening a previous solve left on it (§7.3). Then one question decides
the cost of the visit: **is the solver already sitting at this node's parent's optimum?**

- `last_solved_id == node.parent_id` → **warm dive**: the parent was the immediately
  previously solved node, its basis is live in the solver, and the child differs by one
  tightened bound (or one or more `[0, 0]` fixings for an SOS child). Skip the basis load
  entirely; `reoptimize` is a short dual-simplex run. This is the common case while diving.
- Otherwise → **jump**: load the node's stored parent basis (one refactorization), then
  reoptimize. The bounds and the basis go in together (`load_basis_with_bounds`): the load
  rebuilds the vertex, so the bounds do not move the old one first. `last_solved_id` is
  cleared on every path where the solver moves away from a just-solved optimum
  (prune-after-solve, infeasible, requeue, incumbent adoption), so the warm-dive check can
  never false-positive: ids are unique per branching.

### 5.2a Node propagation (`src/mip/propagate.rs`)

Before a node's LP is solved, the rows of the vars whose bounds just changed are read for the
bounds they imply (`node_bounds`, `Propagator::run`), as presolve reads every row once at
the root. The arithmetic is presolve's own (`Activity`, `Implied`): a row's activity range
over the box, the bound it implies on each of its vars, and the relaxation that makes that
bound hold for every point the engine may return (§7.4).

- **What is read.** The rows of the node's *fresh* vars: those of its own branch entry and
  of its parent's reduced-cost tightenings (§5.5a), which are the lowest `fresh_layers` layers
  of its `bound_changes`. The bounds above them were read when its ancestors were visited. A
  bound a row moves queues the rows of its var, wave after wave, `PROPAGATION_MAX_WAVES` at
  most. The root is not read: presolve has read it. Two things keep a row unread that has
  nothing new to say: a bound queues a row only where it moves the corner a finite side of
  the row is read against (a lower bound under a positive coefficient moves the least
  activity, which the upper side reads), and a side is read for bounds only where some term
  ranges wider than the room the side leaves that corner.
- **Two sets of bounds**, as in presolve: those in force, which the LP sees, and the working
  ones, every implication, which only drive further deductions. An integer var's implied
  bound is rounded to an integer and put in force: it becomes an entry of a new layer of the
  node's `bound_changes`, which the LP sees and the children inherit. A continuous var's
  working bounds end with the call. They carry a deduction from one integer var to another
  through a continuous one, and the LP holds a continuous var to its rows without them.
- **The step.** An integer bound is put in force only where it removes at least
  `PROPAGATION_MIN_STEP` of the var's range in force, and not at a magnitude that counts as
  infinite (§2); otherwise it stays a working bound. Rounding gains a unit at most over what
  the LP holds, which is nothing on a wide range, and a bound that moves a unit per node on
  a range of `1e9` makes a search as long as the range: where the LP holds the var at the
  implied bound, its reduced cost within the dual tolerance, the next node moves it a unit
  further.
- **A contradiction**, a row whose best corner misses a side beyond the row's budget or an
  integer var left no value, implies nothing and prunes nothing. Like presolve's own
  `Infeasible` it carries no proof (§7.3): the node is solved under its own bounds, and the
  engine decides.
- **Once, before the LP.** Every bound is implied before the node's LP is solved, so the
  solver never holds a vertex that an implied bound made stale. A node's rows are read once
  (`fresh_layers` drops to zero): a node a limit put back is solved under the same bounds
  when it is visited again.
- *What holds*: presolve's guarantee (§7.4) at the node. An implied bound keeps, up to
  round-off, every point of the node within the engine's box whose integer vars are exactly
  integral.
- *What it costs*: a pass over the rows read per node, each summed afresh, which shows
  where few long rows meet a small LP, and an entry per implied integer bound, in a layer
  the subtree shares (§4). A node the rows rule out still costs its LP.

### 5.3 Node LP solving and the robustness valves

`solve_node_lp` wraps `reoptimize` and owns error discrimination:

- `Err(Infeasible)` → genuinely infeasible node → prune. Correct and cheap: the engine
  returns it only on a proof checked on the model's data (or on bounds that cross), never on
  a row it merely cannot repair, so an unproven verdict cannot prune a feasible subtree. The
  one gap is the proof's concession (§7.3): a coefficient on an infinite bound counts as zero
  where the error of the multipliers could make it zero, so a node could be pruned wrongly
  only if a coefficient the data leave lay within that error (some `1e-30` of its terms in
  well-conditioned bases) and, times its var's value, made room at every point of the node.
- Any other error, such as a row the dual simplex can neither repair nor prove infeasible
  even after the engine's own start from the slack basis, or `Err(Unbounded)`, which a node
  reports only numerically (its relaxation is bounded where the root's is, and the
  classification search has no objective to improve) → **retry once from the slack basis**
  (all slacks basic), re-solving the node from scratch; a second failure propagates, an
  `Unbounded` as an `InternalError`. The retry is per-node-visit — it cannot mask a
  systematic failure.
- `Ok(Limit)` → the deadline fired mid-solve → the node is pushed back **unsolved** and the
  search returns `Interrupted`. Nothing uses the coherent but non-optimal state as a solved
  node: the next visit starts from its own bounds + basis data, and so repeats any excursion
  of the verification the deadline cut short (§7.5).

Inside the engine, `run_phases` alternates the dual phase (`restore_feasibility`) and the
primal phase (`optimize`) until a state passes verification (§7.5): a phase's own exit test
runs on incrementally updated numbers, so a phase may end on drifted values, and only a
verified state is reported as `Finished`. A vertex no factorization represents, or a row
the dual phase can neither repair nor prove infeasible, starts the solve over from the slack
basis once, inside the engine, before the node's own retry. "No
eligible entering column for a violated row" is not a proof of infeasibility: the dual phase
first rebuilds (fresh factorization, values, reduced costs) and re-examines the row, where a
phantom violation dissolves, and declares infeasibility only if the row's certificate proves
it (§7.3). The rebuild is armed once per stall and any successful pivot re-arms it, so it
cannot loop; a row the proof leaves open is made taboo, and its last resorts end in the
engine's start from the slack basis, then a loud error rather than a verdict.

### 5.4 Incumbents and the feasibility guard

When a node's LP solution is integral within `int_tol` (default `1e-6`) and satisfies every
special ordered set within `Tolerances::feasibility` (`is_candidate`, §5.5b), it is a
*candidate* — not yet an incumbent. Integral means every integer variable the search can
branch on lies within `int_tol` of an integer; a variable whose node bounds fix it cannot be
branched on, and the engine holds it exactly at its value (an integer variable its bounds fix
has no bound tolerance, §7.2). Every solver-produced candidate enters `try_adopt_incumbent`,
which takes the values as the engine computed them (nothing is rounded) and applies one
validation funnel:

1. `candidate_variables_feasible` rejects malformed lengths, non-finite values, crossed
   bounds, violations of the model's bounds (the root's: a warm-start hint fixes a variable
   up to `HINT_BOUNDS_SLACK` outside them, so the node's are not always within them), and
   integer variables off their integer by more than `int_tol`.
2. `sos::values_satisfy` validates the reported values directly against every special ordered
   set at `Tolerances::feasibility` (without consulting node bounds).
3. `Solver::first_violated_row` validates the vector against the rows, the ones presolve
   dropped or rewrote included, within the absolute `Tolerances::feasibility` (default
   `1e-7`) floored at each row's round-off (§7.1).
4. `objective_of` must produce a finite objective. A candidate whose objective cannot be
   evaluated in `f64`, its terms (costs times values) or their sum overflowing, is an
   `InternalError` that says so, since no branching changes it (§7.9); a warm-start completion
   whose objective overflows drops its hint (§5.7).

Post-edit warm-start filtering deliberately remains separate: `incumbent_feasible` checks
the clean `Problem` plus its fix overlay in original user scale before a solver exists. Both
paths share variable/domain validation, but their row representations are not conflated.

The engine verified its own rows and bounds at these very values, within their contract
less the round-off of its own evaluation, so a candidate can fail only on a row presolve
dropped or rewrote:

- Guard **passes** → adopt the values with `objective = c·x`, and close the node: its
  objective is the node's bound.
- Guard **fails** → do not adopt; **branch on an integer variable off its integer** (at
  `int_tol = 0`: children `⌊v⌋` / `⌊v⌋+1` fix its bounds), and the dive resolves the truth.
  A row presolve rewrote holds as written only where its binaries are exactly integral
  (§7.4), and the LP vertex itself, not only its round-off, can put a binary off its integer
  within `int_tol`, or past its bound within its bound tolerance: `-x0 + x3 = 0` with
  `-2 x0 - 10 x3 <= 7.642e-7` puts `x0` at `-7.6e-8` once presolve has rewritten the second
  row. The row as written rejects that point, and the child that fixes the binary holds it
  exactly at its value, where the row holds
  (`a_binary_the_lp_puts_past_its_bound_under_a_row_presolve_rewrites_solves`); where the
  child's point then needs two rows' tolerances at once, the proof leaves the node open and
  the widening moves the rows' slack bounds to reach it
  (`a_node_fixing_a_binary_feasible_only_within_two_rows_tolerances_is_solved`, §7.3). A
  candidate that fails with every integer variable exactly integral, nothing left to branch
  on, is returned as an internal error rather than force-accepted: presolve's reduction did
  not keep that point.

The **big-M caveat**: with `int_tol = 1e-6`, a relaxation value like `y = 1e-6` counts as
integral, and under a row `x <= 1e7 y` it lets `x` reach 10. That point meets the row as
written at its values, so it is a valid answer within the contract, and the search may
report it. Rounding such values, as the API docs advise where an exact integer is needed,
can break the row; the docs warn of it, and a big-M coefficient no larger than the model
needs keeps that room small.

During zero-objective unboundedness classification, the same funnel runs first; only a valid
feasible point (integral and SOS-feasible) returns `Err(Unbounded)`. If classification is
interrupted before an incumbent exists, the public objective is evaluated from the original
model coefficients and the current working values rather than from the temporary zero
objective.

The tolerance is deliberately **absolute**, never scaled by row magnitude: a relative
tolerance (`1e-7·|rhs|`) evaluates to ~100 on a 1e9-scale row and would accept violations
of that size. A false *rejection* from the absolute check is benign (extra exact-fixing
branching); a false acceptance would be a wrong answer.

### 5.5 Node selection, bound, and gap

- **Plunging DFS with best-bound jumps** (`pop_node`): while the last processed node
  produced children (`diving == true`), pop LIFO — cheap warm dives, incumbents found fast.
  When a dive dies out (prune/infeasible/leaf), jump to the open node with the **lowest**
  `lp_bound`, the first of them in the list (the first entry of `OpenNodes`' index, which
  orders the bounds as `<` does and ties by position; `swap_remove`).
- **Global dual bound** = min over open nodes' `lp_bound` (the index's first entry), clamped
  by the incumbent (stale nodes may carry looser bounds than a fresher incumbent). Open list
  empty → the bound *is* the incumbent: proof complete. Valid only between nodes — a popped
  node's subtree is otherwise unaccounted.
- **Gap** = `(incumbent − bound) / max(|incumbent|, ε)` in minimize space (sign-free — the
  formula is direction-invariant). `mip_gap > 0` may stop the search early with a feasible
  solution and `TerminationReason::MipGap`; the default `0.0` demands exact proof and adds
  zero overhead (the check short-circuits). During a positive-gap check, equality of the
  incumbent and global bound is still classified as an exact proof even when the open list
  contains dominated nodes.
- **Pruning** uses `cutoff(incumbent) = incumbent − max(ε, ε·|incumbent|)` with
  `ε = Tolerances::prune_epsilon` (default 1e-9), applied twice per node (`dominated`):
  against the stored parent bound *before* any LP work, and against the fresh objective
  after. A node LP whose objective is not finite, its terms (costs times values) or their sum
  overflowing `f64`, bounds nothing: an `InternalError` that says so (`node_objective`, §7.9),
  so that every bound the search prunes and orders by is finite.
- **Objective lattice** (`ObjectiveLattice`): where every var with a nonzero cost is an
  integer var or fixed in the bounds the search starts from (presolve's fixings and an
  edit's included), the objective at a point whose integer vars are integral and whose fixed
  vars are at their values is `offset + k·step`, `offset` the fixed vars' terms and `step`
  the greatest common divisor of the other costs, exact over their `f64` values (`0.5` and
  `1.5` give `0.5`). A node is then also pruned when its *integral bound* reaches the
  cutoff: the least lattice value at or above its `lattice_bound`, less a margin.
  `lattice_bound` is the LP bound less the vertex's dual slack (`Solver::dual_slack`), each
  non-basic var's reduced cost on its wrong side, which the dual check accepts within its
  tolerance, times the var's range: what a point meeting the rows and bounds exactly can
  gain on the vertex, infinite where a range is. The margin covers the computed vertex
  against the exact one: each cost var's cost times its tolerance, and the round-off of the
  sums and of the rounding, at the most the cost terms add up to within their bounds (an
  infinite bound makes it infinite, and there is no lattice); a step within the margin
  gives no lattice. A state rebuilt for
  an edit or for unboundedness classification (zero objective) computes its own.
  - *What holds*: no exactly integral point of a pruned node, every integer var at an
    integer, every fixed var at its value, every row and bound met exactly, beats the
    incumbent beyond `ε`, the claim of the cutoff alone (§7.1), up to the round-off of the
    reduced costs themselves, which the dual slack does not count, and an answer whose
    computed values the verification keeps while its refined values lower the objective by
    more than the allowance (an excursion's fallback, a bound already held, §7.5).
  - *What does not*: a point the contract accepts that is not exactly integral or exactly
    feasible, an integer var within `int_tol` of its integer or a row met within its
    tolerance, can lie up to a step below the bound, and its node is pruned even where it
    beats the incumbent: the search keeps the integral points (§7.1). `int_tol` plays no
    part in the rule, and an incumbent above its lattice value keeps every node that could
    reach that value.
  - The reported bound is not rounded: an answer can lie below its lattice value by its
    integer vars' `int_tol`, and `Stats::best_bound` bounds every answer still to come.

### 5.5a Reduced-cost tightening (`src/mip/reduced_costs.rs`)

When a node branches under an incumbent, its children start from its bounds less the values
its reduced costs rule out (`tightened_bounds`, called by `branch`). At the node's optimum a
non-basic var at a bound, with reduced cost `d` on its dual feasible side, adds `|d|` to the
objective per unit it moves off the bound, and no other var takes it back. The rule counts
`c`, that reduced cost less its dual tolerance, which covers the round-off it was computed
with (`Solver::cost_off_bound`, user units). A point of the node `s` units off therefore
has objective at least `bound + c·s`, with `bound` the LP objective less the vertex's dual
slack (`Solver::dual_slack`, §5.5). An integer var moves by whole steps: from the first step
whose bound reaches the cutoff on, its values are those of a node `dominated` would prune,
and the children's range for the var ends before them.

- The var sits at the bound it keeps, so the vertex, the basis the children start from and
  their stored bounds are untouched; only `bound_changes` gains an entry per tightened var,
  which the whole subtree inherits (a set branching that fixes the var lays its own entry
  over it, from the bounds in the solver, which keeps more). A later, better incumbent only
  lowers the cutoff, so an entry stays valid.
- The step is computed as `ceil((cutoff − bound) / c)` and then checked: it counts only if
  `bound + c·step >= cutoff` as computed, once corrected by one for the round-off of the
  quotient. A bound that is not finite (an infinite dual slack) tightens nothing, and no
  bound is set at a magnitude that counts as infinite (§2).
- Only integer vars are tightened: their bounds stay integral, which branching relies on.
- *What holds*: the claim of the cutoff alone (§5.5) on the values removed. No point of the
  node that meets its rows and bounds exactly and has the var at a removed value beats the
  incumbent beyond `ε`, up to the round-off of the other vars' reduced costs, which the dual
  slack does not count, as for the integral bound. Nothing is rounded up, so a round-off in
  `bound` moves the claim by that round-off and no more.
- *What it costs*: the tightened entries of a branching, 24 bytes each, are one layer that
  its two children and everything below them share (§4), so they are held once.

### 5.5b Special ordered sets (`src/mip/sos.rs`)

Adapted from Adel Kaleche's Specy/microlp#50. A `Problem` carries special ordered sets
(`mip::sos::SosSet`: SOS1 "at most one member nonzero", SOS2 "at most two, adjacent in weight
order", each a list of structural vars sorted by weight). Sets never reach the engine; the
search enforces them by branching, and they travel with every clone of the problem, so
`MipState::base`, post-solve edits and unboundedness classification keep them. A problem
with a set solves through the search even with no integer var (`Problem::needs_branching`).
A set too small to constrain anything is dropped when added; its numbers (weights, which
SOS2 needs distinct, and the members' bounds, which must be finite) are checked by
`Problem::validate` with the rest.

**When a member counts as zero.** Within the contract every bound is held to, at `[0, 0]`
(`outside_bounds` at `Tolerances::feasibility`), or when its bounds in force are `[0, 0]`.
Nothing is snapped: values are reported as the engine computed them, as an integer var's
are within `int_tol` of its integer (§5.4), so the guard checks the point the engine
verified, and a zero member can read `1e-9`.

**Candidates.** A node's point is a candidate (`search::is_candidate`) when it is integral
within `int_tol` and every set holds within the contract. `try_adopt_incumbent` checks the
reported values directly against the sets at the same contract (`sos::values_satisfy`,
without consulting node bounds), whoever calls it (the warm start included), and that check
is what guards an incumbent: a point it rejects goes to `process_integral_candidate`'s
re-branch, which takes an integer var off its integer at `int_tol = 0`, else a set violated
by a member that is not exactly zero (`zero_tol = None`), whose child sets its bounds to
`[0, 0]` (exact zero for an integer member, within the bound tolerance for a continuous one).

**Branching** is one decision (`choose_branch`): an integer var off its integer first, by
pseudocost, else the most violated set (`sos::most_violated`: the most mass outside the
heaviest group of members the set allows nonzero, the first set on a tie), split
Beale–Tomlin style (`SosSet::split_nz`). With
the counted nonzero members at positions `a..=b` and the weighted mean of their weights
choosing `r` (or the span midpoint `a + (b - a) / 2` for an SOS1 whose weights across `a..=b`
are all equal), SOS1 takes `a ≤ r < b` (left zeroes `> r`, right `≤ r`), SOS2 `a < r < b`
(left zeroes `> r`, right `< r`, `r` free in both): the left child zeroes `b`, the right `a`,
so both exclude the point. `branch_sos` lays the zeroed members over the parent's bound
changes as one layer per child and dives first into the surviving child
that keeps more of the current point's mass (`left_mass >= right_mass`). Integer branching
keeps priority because set children record no
pseudocost. Picking the first violated set instead made the tree grow with the number of
sets: on six synthetic interconnector loss curves (`src/tests/sos_losses.rs`, seeds 0–23),
81,395 nodes against 738, at the same optima. Two rules make the search terminate whatever
the tolerances:

- A member whose bounds in force are `[0, 0]` counts as zero and is never re-fixed, so every
  child fixes at least one member still free, and the free members strictly decrease along
  any path.
- A fixing intersects the member's bounds in force with `[0, 0]`, as `(max(lo, 0), min(hi,
  0))`: a member whose bounds exclude zero gives crossed bounds, so `branch_sos` prunes that
  side immediately instead of pushing a dead node or widening the bounds.

**Presolve.** Dual fixing (§7.4) reads only the rows, which do not hold a set: it would fix an
integer member that nothing in the rows stops at a nonzero bound, two such members in one
SOS1 contradicting it, and the search would answer `Infeasible` for a feasible model.
`build_state` locks every member in both directions (`presolve_with_locks`, marking it as
`Work::dual_fix` marks a var a row resists), so dual fixing leaves the members alone and
still fixes the other integer vars: fixing a non-member cannot break a set. It never touches
a continuous var, and presolve's other reductions are implied by the rows, so a model whose
members are continuous (an SOS2 of convex-combination weights) keeps them.

**Finite bounds** make §5.1's unboundedness classification sound: it proves unboundedness from
one set-feasible point plus a ray of the relaxation, and a ray moves no var with finite
bounds, so it never switches a member on. With an unbounded member it could (`x − y = 0`,
SOS1 `{x, y}`, minimize `−x − y`: the relaxation is unbounded, the only set-feasible point the
origin).

### 5.6 Pseudocost branching (`src/mip/branching/`)

The driver learns **pseudocosts**: per variable and direction, the average objective
degradation per unit of fractionality observed across solved child nodes.

- *Recording*: when a node with `branch_var = Some(var)` solves, its creating branch
  (`branch_up`, `branch_frac`) contributes
  `max(0, z_child − parent_bound) / branch_frac`. The root and every
  infeasible/interrupted node record nothing.
- *Selection*: maximize the product score
  `max(est_down·f_down, ε) · max(est_up·f_up, ε)` — variables whose BOTH directions hurt
  the relaxation are the ones worth deciding early. Before any observations exist, estimates
  fall back to `|objective coefficient| + ε` — with uniform coefficients this degrades
  gracefully to most-fractional.
- *Dive order*: of the two children, the one with the LOWER estimated degradation is pushed
  last (popped first) — dive toward the side more likely to stay feasible and good.

### 5.7 Warm starts

`SolveOptions::warm_start` accepts a (possibly partial) assignment. Evaluation happens once,
right after the root LP: fix the hinted variables to their (rounded, bounds-checked) values,
LP-complete the rest, and if the completion is integral, adopt it **through the same
feasibility guard as every other incumbent** — hints get no shortcut. Then restore the root
state (bounds back, root basis reloaded, everything recomputed, and re-solved, which only
verifies it unless the load had to repair it) so the search starts from the true
relaxation. A hint that names a variable outside the problem or gives a value that is not
finite is invalid input, refused by `Problem::solve_with` (§2). Beyond that, hints are
advisory by design: out-of-range values, values the engine's scaled units cannot hold,
infeasible or fractional completions, completions whose objective overflows `f64`, and
completions that fail with an engine error all just drop the hint with a debug log — a bad
hint must never break a solve.
Dropping one costs at most speed, since the search solves the whole model without it (a node
LP's error, after its retry, stays fatal: skipping a node could lose the optimum). Only the
`Unbounded` verdict a completion can give during unboundedness classification (§5.4) is
returned, once the temporary bounds and root basis have been restored; an error restoring
them propagates.

A warm start seeds the *incumbent*, which powers pruning; it does **not** carry the search
tree. Restarting the same model with an unchanged hint and the same deterministic node
budget repeats the same search prefix. Wall-clock cutoffs may vary, but still retain no
frontier. Consequently:

- To **continue** an interrupted solve of an unchanged problem: use `SolveOutcome::resume` —
  it keeps the open list and continues where it stopped, budget-for-budget.
- Restart-with-hint is the right tool when the problem **changed** (edits) or the state was
  lost. In a restart loop, once the carried hint stops improving, grow the budget so a later
  round can progress beyond the repeated search prefix (see
  `tests/suite/cases/warm_restart.rs`).

### 5.8 Post-solve edits

Applying post-solve edits to whatever internal state the search ended in — an incumbent
*leaf*, with branch bound-fixings still applied — would let feasible edits report
`Infeasible`. The edit model makes that impossible:

```mermaid
sequenceDiagram
    participant U as user
    participant S as Solution (MILP)
    participant M as mip::reedit_and_resolve
    U->>S: add_constraint / set_rhs / set_obj_coeff / fix_var / unfix_var
    S->>S: mutate state.base (push row, set a rhs or a cost) or state.fixed (insert/remove)
    S->>M: reedit_and_resolve(state)
    M->>M: drop the open tree (its bounds may exclude new optima)
    M->>M: old incumbent still feasible for base+fixed? (cheap check)
    M->>M: yes → seed options.warm_start with it
    M->>M: run(effective_problem(base, fixed), options) — fresh search
    M->>S: new MipState (base/fixed restored onto it)
    S->>U: new SolveOutcome
```

`base` is a clean copy of the user's problem that accumulates edits; `fixed` is the
`fix_var` overlay (so `unfix_var` can restore original bounds). Every edit re-solves the
*composed* problem from the root, warm-started by the surviving incumbent. Edits exist only
on a validated `Solution`, including a feasible-but-unproven one; an `InterruptedSolve`
cannot be edited. Keeping the open tree would be valid only for an edit that tightens (a row
added, a right-hand side tightened, a var fixed), which no edit does yet.

A pure LP edits its one `Solver` in place instead (`add_row`, `set_var_bounds`,
`set_rhs`, `set_obj_coeff`, §3.1) and re-solves from its basis: an added row, a fix or a new
right-hand side keep the basis dual feasible (dual simplex), a new cost or a released fix
keep it primal feasible (primal simplex). `Solution::add_constraint` returns the new row's
`Constraint` handle, numbered after the problem's rows and those added before it, which
`set_rhs` and `dual` take like any other. `unfix_var` returns `Result<(SolveOutcome, bool), Error>`, so every
limited re-solve remains typed explicitly.

### 5.9 Interruption and resume, end to end

Timing is centralized without hiding the entry points' different policies:

- A pure LP's initial timer starts before presolve and `Solver::try_new`, so construction and
  the initial simplex solve share one deadline. `SolveOutcome::resume_with` uses its explicitly
  supplied fresh budget; LP edits use the current operation time limit. `timed_lp_call` always accumulates
  elapsed time, including calls that return an error.
- A MILP's initial run and each post-edit rebuild use its `SolveOptions`. `resume_with`
  replaces all three per-call controls on the retained search state with exactly the supplied
  `time_limit`, `node_limit`, and `mip_gap` values; `None` means unlimited budgets or no gap
  target. Plain `resume()` instead passes back the options used by the immediately preceding
  solve or resume call.
- Every deadline is the call's start plus its limit (`deadline_after`); a limit too long to
  add to the clock, such as `Duration::MAX`, is no limit.

MIP interruption points, in loop order, are: empty open list; when a positive gap target is
active, exact incumbent/bound equality and then the gap target; deadline; then node budget.
Checking proof conditions first prevents a completed proof from being mislabeled as interrupted
or merely gap-satisfied. `node_limit` is per search call, so every `resume` receives a fresh node
budget; the retained frontier still supplies continuity between calls. An interruption puts
the node it popped back where the pop took it (`put_back`), the dive as it was, so a resume
pops that node first. The node limit stops before a node's LP, the solver where the last
node left it, so a search it slices pops every node an uninterrupted search would and ends
on its point, with the same nodes and LP iterations
(`a_search_sliced_by_the_node_limit_takes_the_nodes_of_an_unlimited_one`). A deadline that
cuts a node's LP short has that LP solved again from the node's stored basis, which can end
at another vertex than the uninterrupted solve: from that node on, the resumed search can
pop other nodes.

`SolveOutcome` makes answer safety structural:

| Outcome | Status/reason | Accessors |
|---|---|---|
| `Solution` | `Optimal / ProvenOptimal` | objective, values, gap, stats, edits |
| `Solution` | `Feasible / MipGap`, `TimeLimit`, or `NodeLimit` | objective, values, gap, stats, edits |
| `Interrupted` | `TimeLimit` or `NodeLimit` | reason, stats, resume only |

A limit is an outcome, never an `Error`. Solve failures use `Infeasible`, `Unbounded`,
`InvalidOptions`, `InvalidOperation`, or `InternalError`.

---

## 6. Public API tour

```rust
let mut problem = Problem::new(OptimizationDirection::Minimize);
let x = problem.add_integer_var(3.0, (0.0, 10.0));
let y = problem.add_var(4.0, (0.0, 10.0));
problem.add_constraint(&[(x, 1.0), (y, 2.0)], ComparisonOp::Ge, 5.0);

let mut options = SolveOptions::default();
options.time_limit = Some(Duration::from_secs(10));
options.node_limit = Some(100_000);          // deterministic alternative
options.mip_gap   = 0.01;                    // stop at a proven 1% gap
options.warm_start = Some(vec![(x, 2.0)]);   // advisory hint
options.tolerances.feasibility = 1e-7;       // expert knobs, see §7

let mut outcome = problem.solve_with(options)?;
if matches!(
    outcome.termination_reason(),
    TerminationReason::TimeLimit | TerminationReason::NodeLimit
) {
    let mut resume = ResumeOptions::default();
    resume.time_limit = Some(Duration::from_secs(10));
    outcome = outcome.resume_with(resume)?;
}

if let Some(sol) = outcome.solution() {
    let _ = (
        sol.status(),
        sol.termination_reason(),
        sol.objective(),
        sol.var_value(x),
        sol.gap(),
        sol.stats(),
    );
}

// resume() would reuse the satisfied gap. resume_with(default) replaces it
// with no gap target and continues toward exact proof.
let outcome = outcome.resume_with(ResumeOptions::default())?;
```

Reading values: `var_value`/`iter`/indexing return the values as the engine computed them:
the incumbent's for a MILP with an incumbent, the optimal live working values for a pure LP.
An integer variable's value lies within `int_tol` of an integer, not necessarily on it, and a
fixed one's on it (round it where an exact integer is needed, §5.4; `var_domain`, on the
`Problem` and on the `Solution`, tells which variables are integer or boolean). Interrupted
outcomes expose no answer-value accessors.

Duals: `Problem::add_constraint` returns a `Constraint` handle, and a pure LP's `Solution`
reports `dual(constraint)`, `duals()` and `reduced_cost(var)` (`None` for a problem that
solves through branch & bound: one with integer or boolean variables, or with a special
ordered set). They are
read off the final basis when the solution is built (`Solver::duals`, multipliers refined
once, like those the optimality check accepted), unscaled to user units (a row's dual times
its row factor, a reduced cost over its column factor) and negated for `Maximize`: a dual is
the rate of change of the user's objective with the row's right-hand side. A row whose
slack is basic, or that the engine does not hold (every point satisfies it, or presolve
dropped it), has dual zero; a row `Solution::add_constraint` adds is numbered after the
problem's, and its handle is returned by the call. Every edit recomputes them.

---

## 7. Numerical policy: one tolerance model

Every layer holds a point to one contract: the user's absolute tolerance, floored at the
round-off of the quantity checked (§7.1). The engine holds a box just inside it, the
contract less the round-off of its own evaluation (§7.2); the infeasibility proof certifies
that box, integer and fixed vars on their bounds (§7.3), presolve keeps its integral points
(§7.4), and the end of a solve checks the answer against the contract on the model as
written (§7.5). Every other constant is a property of `f64` or of the factorization. The
model is `src/solver/tolerances.rs`.

**User-facing knobs** (`SolveOptions`, and its `Tolerances`):

| Knob | Default | Gates |
|---|---|---|
| `presolve` | `true` | the exact reductions of §7.4 before the solve; off, the engine gets the model as written |
| `dual_fixing` | `true` | whether presolve may fix integer vars by an optimality argument, which keeps an optimum rather than every integral point (§7.4); off when a warm-start hint is given |
| `int_tol` | `1e-6` | whether a value counts as integral, for acceptance only (§7.1): an integral LP point is adopted as computed and closes its node, so integer values are reported within it (§5.4); the integer `Solution::fix_var` fixes a value at; the post-edit incumbent prefilter's integrality. Finite, in `[0, 0.5)` |
| `mip_gap` | `0.0` | early-stop proof quality (relative gap, §5.5) |
| `tolerances.feasibility` | `1e-7`, absolute, at least `1e-10` | the contract (§7.1), which presolve, the engine, the incumbent guard, the LP answer check and the post-edit incumbent prefilter all hold to |
| `tolerances.prune_epsilon` | `1e-9` | the pruning cutoff's slack (§5.5) |

**Internal constants** are documented at their definitions: the search's in
`src/mip/params.rs` (`SCORE_EPS`, `PSEUDOCOST_INIT_EPS`, `BRANCH_FRAC_GUARD`,
`GAP_DENOM_GUARD`, `HINT_BOUNDS_SLACK`), the engine's in `src/solver/`, and
`INFINITE_BOUND` (`2^52`) in §2. The subsections below name the ones the tolerance model
rests on; among the others, `MIN_DUAL_EDGE_WEIGHT` (`1e-4`) floors the dual steepest-edge
weights, and `DEADLINE_CHECK_INTERVAL` (`1000`) is the number of pivots between deadline
checks.

The layering: `feasibility` is the contract presolve, the engine and solution acceptance
hold to; the engine's tolerances decide *simplex* questions; `int_tol` decides *integrality*
questions; `prune_epsilon` decides *tree* questions.

### 7.1 The contract, and what an answer means

A point `x`, in user units, meets the contract when:

- every row's slack `b − a·x` lies in its range (`[0, ∞)` for `≤`, `(−∞, 0]` for `≥`,
  `[0, 0]` for `=`) within `row_tolerance(f, m) = max(f, 1e-14·m)`, `f` the feasibility
  tolerance and `m = |b| + Σ|a_j x_j|` at the point;
- every bound holds within `bound_tolerance`, the same rule at that bound's magnitude, each
  bound with its own;
- in a MILP, every integer var lies within `int_tol` of an integer. The tolerance only
  accepts: the rows may rely on the offset (§5.4), while presolve, the search and the proofs
  keep the integral points, every integer var at an integer within its bounds, up to the
  qualifiers of §7.3 and §7.4, and need not keep any other;
- every row presolve dropped or rewrote holds as the user wrote it, by the same rule.

`outside` is the one comparison, `value < lo − tol || value > hi + tol`; a value or a row
activity that is not finite is outside. A row is summed in compensated arithmetic
(`implied_slack`: products exact, the sum within about an ulp of the result), so a verdict
does not depend on the order of the terms. The tolerance is absolute (§5.4 says why); only
its round-off floor is relative. The engine, the incumbent guard, the LP answer check and
presolve share `row_tolerance`, `bound_tolerance` and `outside`, so no two of them disagree
about a residual (`property_counterexample_with_bound_slack_one_ulp_over_the_row_budget`).
Every solution is checked against the model as written: an LP's on every solve, edit and
resume (`SolveOutcome::from_lp_stop`), a MILP candidate by the incumbent guard (§5.4).

What an answer means:

- **`Optimal`**: for an LP, the reported point meets the contract, and the reduced costs of
  its basis, recomputed from the multipliers refined once (§7.5), are dual feasible within
  `dual_tol`, `1e-10` in the user's units as in the engine's (§7.2), the units of a slack
  being those of its row's activity divided by the row's largest coefficient as written, so
  that no factor a row is written at hides an improving edge or ray
  (`an_improving_ray_through_a_row_written_large_is_found`). It is optimal at its vertex,
  not over every point of the contract: the contract being absolute, a small coefficient
  beside a large one lets a point within it move the objective far, so on an
  ill-conditioned model the reported objective can lie far from the exact optimum of the
  model as written. For a MILP, the incumbent meets the contract, and no integral point
  within the engine's room (fixed vars at their values), up to the round-off sliver, is
  better beyond the pruning epsilon (§5.5) and the vertex freedom above: every other node
  was pruned by its bound, or by its integral bound, which holds for the exactly integral
  points (§5.5), or proven infeasible. The proof's concession and presolve's round-off can
  hide a better integral point, as they can cause a wrong `Infeasible` (§7.3, §7.4). The
  incumbent need not be integral, and can be better than every integral point: under the
  big-M caveat of §5.4, a facility's binary at `1e-7` lets it serve all the demand, at a
  cost of `20.00001` where the best integral point costs `110` (the model of
  `a_branch_that_fixes_a_big_m_binary_is_kept` at the default `int_tol`).
- **`Infeasible`**: a proof, summed from the model's data, that no point has every row and
  every continuous var within the room the engine can give it, the integer and fixed vars
  within their bounds (§7.3); never a row the simplex could not repair. A model feasible
  only beyond that room, through the round-off sliver of its rows (`(α − δ, τ]` for a slack
  the proof grants its widening room, `(α − E, τ]` with `E ≤ δ` for the one it is about,
  §7.3), is reported infeasible.
  For a MILP, every node is so proven or has crossing bounds: no integral point lies within
  the engine's room, up to that sliver and the proof's concession. A model with none is
  answered `Infeasible` (`a_model_feasible_only_off_its_integers_is_infeasible`) unless the
  search lands on a point the contract accepts, an integer var off its integer or a fixed
  var off its value, which it then returns: either answer is right, and which one comes can
  depend on presolve and the objective
  (`a_model_feasible_only_off_its_integers_minimizing_its_binary_is_answered_either_way`).
  An edit that fixes a var at a value only such points meet leaves a model with none
  (`a_fix_at_a_value_only_points_off_their_integers_meet_is_answered_either_way`).
- **`Unbounded`**: for an LP, a point the verification accepted, which the primal phase
  started on, and an improving ray, priced on fresh data, from a column whose blocking
  entries are zero within their error, or unresolved but keep their vars within their
  tolerances from that point up to the magnitude taken for infinite (§7.7); for a MILP, a
  ray of the root's relaxation and a point the incumbent guard accepts (§5.4). A model with
  no integral point within the engine's room whose relaxation is unbounded is answered
  `Unbounded` where the search lands on a point the contract accepts, an integer var off its
  integer or a fixed var off its value, else `Infeasible`, and which one comes can depend on
  presolve
  (`an_unbounded_relaxation_feasible_only_off_its_integers_is_unbounded_or_infeasible`).
- **`InternalError`**: the solve could not reach an answer it can verify, and says so; no
  answer that fails the check is returned. Within the recommended coefficient range (§7.7)
  it is a bug or a known limitation (§7.9); outside it, the message names the constraint and
  the variable of the widest spread.

### 7.2 The engine's box

The engine works in scaled units (§2) and holds each quantity to its contract less what its
own evaluation can get wrong:

- **Rows** (`slack_tol`): a basic slack is within its row inside `α = τ − δ`.
  `τ = row_tolerance(f·r, m)` is the user's contract times the row's factor `r`, a power of
  two, at the row's magnitude at the current values; `δ = min((n + 2)·2^-53·m, τ/2)` for `n`
  terms (`slack_margin`) is the round-off of the engine's plain `f64` sum and of the
  boundary's compensated one. Where the cap binds (more than 43 terms at the round-off
  floor, `plain_sum_resolves`), the engine sums the row in compensated arithmetic too. So
  it does where a plain sum puts the slack beyond its edge by at most `2δ` (`row_slack`):
  there the exact slack can lie within `α`, where the proof, summed exactly, cannot prove
  the row violated (§7.3). A plain acceptance stands, `δ` covering its round-off. `α`
  follows the values, refreshed whenever the rows are checked.
- **Vars** (`structural_tol`): every structural var gets its whole bound contract, `f / s_j`
  in scaled units floored at the round-off of the bound; the reported value is the engine's
  times `s_j`, exactly, so it needs no margin. The one exception: an integer var its bounds
  fix (a branch, an edit, presolve) has no tolerance, and the engine holds it exactly at its
  value, a basic one leaving the basis onto it (a fixed leaving var lands on its value). A
  row presolve rewrote holds as written only where its binaries are exactly integral (§7.4),
  and the search cannot branch on a var its node fixes (§5.4).
- **Nothing is snapped** (`reported_values`): the values reported are those the engine
  computed and verified. An integer var's value lies within `int_tol` of an integer, not
  necessarily on it, and a fixed var's within its bound tolerance of its value (a fixed
  integer var's on it). The user rounds where an exact integer is needed, with the big-M
  caveat of §5.4.
- **Non-basic state**: a non-basic var sits exactly at a bound in force, or between its
  bounds where a bound change left it, and its state names that bound, never a tolerance
  test (§3), so a var whose range is narrower than its tolerance can move from one bound to
  the other. A var that left the basis where it sat, past a bound within its tolerance, is
  at that bound.

The box closes the contract: a row the engine accepts is computed within `α` of its range,
its exact slack within the plain sum's round-off of that, and the boundary's compensated sum
within about an ulp of the exact one, both within `δ`, so the row passes the boundary at
`α + δ = τ`. The price is the sliver `δ`: a point that needs some row within `δ` of its
contract is not in the box.

| Comparison | Tolerance | Constants |
|---|---|---|
| Is a basic slack (row) within its bounds? | `slack_tol` (above) | `ROUNDOFF_FLOOR = 1e-14` |
| Is a structural var within its bounds? | `structural_tol` (above) | |
| Is a reduced cost zero? | `dual_tol`: `EPS` in the engine's units and in the user's (a slack's per unit of its row's activity divided by the row's largest coefficient), so that a cost a column factor shrinks still counts (`a_cost_tiny_beside_its_columns_coefficients_decides_the_optimum`), floored at the round-off of `\|c_j\| + Σ\|a_ij y_i\|`, refreshed with the multipliers | `EPS = 1e-10` |
| Is a tableau entry a pivot? Do its two computations agree? | §7.7 | `dual_pivot_tolerance`, `primal_pivot_tolerance`, `PIVOT_GROWTH_TOL = 1e-9`, `PIVOT_AGREEMENT_TOL = 1e-7`, `REFINEMENT_MAX_STEPS = 10`, `REFINEMENT_RATIO = 1/2` (the primal column's refinement) |
| Does a certificate prove infeasibility? | its gap beyond the room of its terms (§7.3) | `REFINEMENT_CONVERGED = 2^-53`, `REFINEMENT_MAX_STEPS = 10`, `REFINEMENT_RATIO = 1/2`, `COMPENSATED_ERROR = 16·2^-104` |
| Is an LU pivot column singular? | its eligible part below `LU_SINGULAR_REL` of its largest transformed entry, once per elimination applied to it (§7.7) | `= ROUNDOFF_FLOOR` |

### 7.3 Infeasibility only from a proof

When no var can enter a violated row or absorb its move (§7.6), the ratio test concludes
nothing (`DualRatioTest::NoCandidate`): its row leaves out genuine entries below the pivot
tolerance, and can take the round-off of a computed vertex for a violation.
`src/solver/proof.rs` decides, on fresh data (after a rebuild, where a phantom violation
from drift dissolves):

- *The certificate*: the row of the basis inverse `ρ` combines the rows into one equation
  `p·z = β` over every var, the leaving var's coefficient one and every other basic var's
  zero, summed from the model's data in compensated arithmetic (the scaling is by powers of
  two, so the scaled data are the user's exactly). It proves infeasibility when the largest
  value `p·z` takes over the bounds falls short of `β` by more than the room of its terms.
  `ρ` is refined twice in doubled precision: through an ill-conditioned basis, its residual
  alone, times a huge bound, can void the proof of an infeasible node
  (`an_ill_conditioned_basis_does_not_void_a_nodes_proof`). Where two steps do not converge
  and the proof fails, `ρ` is refined again, for up to `REFINEMENT_MAX_STEPS` steps while
  each correction is at most `REFINEMENT_RATIO` of the one before (Demmel et al. 2006), and
  judged again where that converges
  (`an_infeasible_lp_of_nearly_dependent_rows_is_proven_infeasible`). A coefficient on a
  finite bound counts however far it cancelled, since it can be the data's own (`1` and
  `−(1 + 2^-50)` leave `−2^-50`: `room_through_a_round_off_coefficient`). A row whose
  multiplier would need its slack's infinite bound is left out, and a number that is not
  finite voids the proof. A multiplier within its estimated error (its second correction,
  where the refinement converged in two steps) counts as zero, whatever its sign:
  refinement noise in a multiplier whose exact value is zero can give a non-basic var a
  coefficient beyond the round-off of its sum, voiding the proof on an infinite bound
  (`a_multipliers_noise_does_not_void_a_proof`,
  `a_facility_milp_whose_node_proof_meets_a_multipliers_noise_solves`). Changing a multiplier
  preserves the certificate identity; the basic-column concession for the change below is
  estimated, not a verified forward-error enclosure.
- *The concession*: on an infinite bound a coefficient voids the proof unless it lies
  within the round-off of its compensated sum or, a basic var's, within what the
  multipliers' error carries into it (their second refinement corrections, where the
  refinement converged to `REFINEMENT_CONVERGED` in two steps, carried through the var's
  entries; in a row whose multiplier counts as zero, the multiplier plus its correction:
  `a_multiplier_taken_as_zero_concedes_what_it_moves`); then it counts as zero. A basic
  var's coefficient is zero for the exact multipliers
  (`issue_48_switchable_dc_network_solves`). A non-basic var's is its tableau entry, which
  the arithmetic cannot tell from a residual within that error, and counted as zero there it
  proves feasible models infeasible
  (`an_unbounded_lp_of_nearly_dependent_rows_is_not_proven_infeasible`), so it gets the
  round-off alone (`a_non_basic_vars_residual_does_not_void_a_proof`). No fixed threshold
  would do: one at the round-off of the terms takes the data's `2^-50` for zero, and a lower
  one fails the proofs of infeasible models. A refinement that converges only after its
  second step concedes the round-off alone, and counts every multiplier as it is, so
  refining longer never widens what a proof concedes
  (`a_long_refinement_concedes_no_non_basic_coefficient`). What is left: a coefficient the
  data leave within what is conceded counts as zero and could prove a feasible model
  infeasible, a non-basic var's within the round-off of its sum, some `1e-30` of its terms,
  or a basic var's whose column a row left out or counted as zero reaches; and one within
  the round-off of its sum of zero whose computed sign picks a finite bound where its exact
  sign picks an infinite one counts at the finite bound, where the exact certificate is
  void.
- *The room*: the gap must exceed what the engine can give the terms, each to the farthest
  value `f64` holds within its room (`band_edge`) times its coefficient: the leaving var its
  tolerance (`α − E` for a slack, below; the bound contract for a structural var, none for
  an integer var its bounds fix), every other term its widening room (a structural var's
  tolerance, a slack's `α − δ`; none for a bound already widened, an integer var or a fixed
  structural var), plus `A`, the round-off of the compensated sums (`compensated_error`:
  `(T + 1)·max(1, (N + 2)/8)·16·2^-104` of their magnitude for `T` terms, the longest sum
  of `N`, a bound whatever the count). The rooms are rounded up from their exact values and
  the leaving var's is taken off the compensated gap, so rounding errs against the proof. So
  a proof says that no point has every term within the room the engine can reach, and a row
  it leaves open is the last resorts', which reach that room: rows that agree only within
  their tolerances together are solved
  (`a_node_feasible_only_within_its_rows_tolerances_is_solved`). A model whose points all
  need more room is reported infeasible.
- *The cut*: a leaving slack's room is `α − E`, with
  `E = min(4u·min(|s|, |e|) + 4(n + 2)^2·u^2·m + 2A + u·|g|, δ)` (`leaving_slack_cut`,
  `u = 2^-53`): a bound on the error of the compensated sum that found the slack at `s`,
  beyond the edge `e` of its room, for a row of `n` terms at magnitude `m`
  (`implied_slack_error`; `s` capped at `e`, beyond which the verdict is certain), the
  allowance twice and the rounding of the gap `g`. Where the certificate is the slack's row
  alone, as when no basic structural var lies in it, a row the engine finds violated is
  then either proven infeasible or, some var's room closing its gap, reached by the
  widening, whose target for the slack is `α − E`
  (`a_node_point_within_the_round_off_of_its_rows_room_is_solved`,
  `a_point_round_off_beyond_its_rows_room_is_proven_infeasible`). There the errors come to
  at most `2u·m` and terms in `u^2`, within `δ`; the cap keeps the slack at least `α − δ`,
  the room every other slack gets, where a certificate of several rows has an allowance
  beyond its row's round-off.
- *A failed proof* makes the row taboo (§7.8) until a rebuild.
- *The last resorts*, when only taboo rows are left on fresh data and one failed its proof:
  1. Once per rebuild, the dual ratio test over the genuine entries of that row, refined
     (§7.7), whatever their size (`genuine_entry_step`). The proof counts them too, and
     such an entry can be a row's only repair (`1.5e-15` beside `1.95` in
     `wide_coefficients_reached_by_a_partial_move`); a row the proof leaves open has one
     unless a non-basic coefficient within the multipliers' error keeps it open, which
     neither concedes (§7.9).
     It comes after every regular pivot and every other row's proof, since its step is huge
     and the basis it leads to ill-conditioned.
  2. The widening (`certificate_repair`): the non-basic vars whose certificate coefficients
     are above round-off, sitting at their bound in the direction that helps, have that
     bound widened by their widening room, largest reach first, until the leaving var is
     within its room of its target (a slack, `α − E`:
     `the_repair_lands_a_slack_within_its_tolerance_less_the_proofs_cut`), and move onto
     it; the side keeps no tolerance (a slack, only `δ`).
     The widened bounds stay in force for the rest of the solve, each side widened at most
     once, and the dual simplex goes on over them with the cycling detection restarted: the
     dual phase over the box the proof certifies, reached bound by bound
     (`the_repair_moves_vars_past_their_bounds_within_their_tolerances`). Integer vars and
     fixed structural vars are never widened: a rewritten big-M row holds exactly at an
     integral binary, and presolve checked the rows it substituted a fixed var out of at its
     value. The boundary's checks and the edits see the model's bounds (`model_bounds`), a
     widened slack's bound follows its row's room before each verification
     (`refit_widened_slacks`), and every solve restores the model's bounds
     (`restore_model_bounds`).

  Then the phase fails: no var can repair the row, and it proves nothing. The solve starts
  over once from the slack basis (`run_phases`), whose path can avoid that row, and fails
  loudly where that ends at such a row too. The search prunes a node only on a proof (§5.3).

### 7.4 Presolve's guarantee

Presolve (`src/presolve/`, module docs) applies only exact reductions: it drops rows the
emitted bounds make redundant, and in a MILP it rounds and tightens integer bounds, fixes
integer vars (forcing and singleton rows, dual fixing) and tightens the big-M coefficients
of binaries. A continuous var keeps its bounds as written: a fixing, or a row turned into
bounds, would take room the model leaves it, and the rooms of several vars can add up in a
row presolve keeps.

What it keeps: every point of the model as written within the engine's box whose integer
vars are exactly integral, up to round-off (dual fixing keeps an optimum instead, and
`SolveOptions::dual_fixing` or a warm-start hint turns it off). Every decision is made in
user units against the engine's contract:

- a row is held to the engine's budget, `slack_tol(f, m, n)`, at the magnitude of the corner
  the decision is about (never of the whole box, so a bound of `f64::MAX` cannot inflate
  it), the right-hand side as written and fixed terms not substituted out;
- activity ranges reach `Σ|a_j|·bound_tol_j` beyond the emitted bounds, since a var may sit
  outside them by its bound tolerance, and a bound implied by a row is relaxed by the row's
  budget, the round-off of the cancellation it came from and that slack, over the
  coefficient;
- an integer var's implied bound keeps every integral value that meets the row within its
  budget, and a forcing row fixes the var only where no other integer lies within the room
  the row leaves it;
- a big-M row rewritten by coefficient tightening admits no point beyond the row's contract
  and keeps every point of its budget whose rewritten binaries are exactly at one: its
  binding branch is relaxed by the contract the rewrites take out of it, and its bound
  derived from the one as written in compensated arithmetic, rounded outward; where that
  arithmetic overflows `f64`, the row is given back as written (`Work::hold_rewrites`), which
  keeps every point, since a rewrite only tightens the relaxation;
- a row whose vars are all fixed is judged as the boundary judges it once dropped: as
  written, by `row_violation`, against the full contract.

Not kept: a point beyond the box by less than the round-off of evaluating a row (a working
bound keeps only the budget of the row that implies it), and a point within the box only
with an integer var off its integer, within `int_tol`, under a coefficient that makes the
offset count: fixing, tightening or rewriting that var takes it away (§7.1).

The rows presolve dropped or rewrote stay checked, as written, against every solution
(validation rows, §7.5), so a reduction that lets through a point the model rejects costs
pivots or fails loudly, and never returns that point. A reduction that cuts points the model
admits does not show there, only as a worse optimum or an `Infeasible`: that is why presolve
applies only exact reductions. Presolve's own `Infeasible` carries no certificate: the solve
then goes on with the model as written (`presolve::reduced_model`), where the engine
decides. An `Infeasible` the engine proves on the reduced model is final. `Mode::Lp` applies
only reductions that keep the feasible set, so the live solver stays sound under every later
edit; `Mode::Mip`'s are sound because MILP edits re-solve from the untouched base problem
(§5.8).

### 7.5 The end of a solve

`run_phases` alternates the dual and the primal phase until a state passes verification: a
phase reports `Finished` only after `verify_primal` and exact reduced costs (recomputed
where pivots updated them incrementally).

- *Check* (`check_rows`): every basic slack is re-derived from its row at the current values
  (`row_slack`: plain, or compensated where `δ` is capped or the plain sum rejects the
  slack within `2δ` of its edge, §7.2), so a row's violation lives in its slack, where the
  dual simplex sees it; the slack tolerances are refreshed; and the basic values must solve
  every row whose slack is non-basic within that slack's tolerance, on the side the residual
  moves it (a widened side: `δ`). The starting vertex and an added row set their slacks by
  the same evaluation: the starting vertex, every slack basic, counts as verified as it
  stands, and the dual phase sees an added row's true violation from its first step.
- *Refinement* (`refine`): one step, the residual of every row whose slack is non-basic
  summed in compensated arithmetic, which sees what a plain sum over large terms rounds
  away, solved through the factorization. It runs where the rows hold too, since a residual
  they accept can sit in any basic var and the basis can amplify it into the objective
  (`a_residual_the_rows_accept_is_refined_out_of_the_values`). It is undone where it turns
  values the rows accept into ones they reject.
- *The undo rule* (`refined_first`), where the refinement turns values the bounds accept into
  ones that miss a bound, as the exact values of an ill-conditioned vertex can: the computed
  values stay, within the contract, and once the dual check accepts the vertex they are
  weighed against the refined ones. Where some bound the refined values miss is not held yet
  and they lower the objective by more than the allowance, the phases go on from them
  instead, at the cost of a phase round, and the bounds they miss are held for the rest of
  the attempt (`held`, cleared with absorption's record on both attempts). The allowance
  (`refinement_gain`) is `Σ_B |c_j| tol_j`, what basic vars each within its bound tolerance
  of its refined value move the objective by, which the contract cannot tell apart, plus the
  round-off of the objective's plain sums
  (`computed_values_within_their_tolerances_of_the_vertex_stay`,
  `a_vertex_whose_exact_values_miss_a_bound_goes_on_from_its_refined_values`). The answer
  the first excursion starts from is kept (`fallback`): where the excursion ends worse than
  it beyond the allowance, fails or meets the deadline, the attempt ends there
  (`keep_the_better_answer`), at the deadline still with `Limit`, from where a later call on
  the same LP ends at once. A node the search pushes back starts again from its own basis
  (§5.3) and runs the excursion again, so where every visit's time slice is shorter than the
  excursion, such a node is interrupted at each visit. Exact values the bounds reject can
  lead far, as in models feasible only within the contract
  (`an_excursion_on_refined_values_that_ends_worse_returns_to_the_answer`).
- *Dual check*: the reduced costs recomputed on multipliers refined once
  (`refine_multipliers`: the residual `c_B - Bᵀy`, each entry summed in compensated
  arithmetic, solved through the factorization). A solve leaves the multipliers with the
  round-off of the basis inverse, which a coefficient far below its row's others carries
  into reduced costs beyond their tolerance, and each primal phase would pivot back over it
  (`phases_settle_on_the_reduced_costs_of_refined_multipliers`). A rebuild within the primal
  phase refines them too: a ray is declared, and a phase that made no pivot ends, only on the
  reduced costs of a rebuild or of the verification.
- *The ladder*, where a row still misses: the values recomputed through a fresh
  factorization and refined, then, where the threshold in force is lower, through one at
  `LU_STABLE_THRESHOLD = 0.5`, whose pivots bound the growth of the factors; a factorization
  that repairs the basis leaves another vertex, unverified, to the phases. When no
  factorization represents the vertex, the solve starts over once from the slack basis, with
  the model's bounds, no absorption spent and no bound held. Only then is the failure a loud
  `InternalError`.
- *Report*: the objective is recomputed from the verified values, which are what is
  reported, so they pass the boundary's compensated check (§7.1).
- *Takeover*: an LP answer that misses a row presolve dropped or rewrote is no error: the
  engine adds the row (`hold_validation_rows`, through `add_row`) and resumes from
  its basis within the call's deadline, once per row, so a reduction presolve got wrong
  costs pivots, not the answer. A miss of an engine row or a bound after that is an
  `InternalError`. A MILP candidate that misses a validation row is rejected and its node
  branched (§5.4).

Between phase exits, every recompute of the basic values sums `b − N x_N` in compensated
arithmetic: a plain sum keeps the round-off of a row's cancelling terms, which its tolerance
covers but the solve carries into rows it can miss many times over
(`a_cancelling_row_leaves_no_round_off_in_the_recomputed_values`). A recompute is no
verification: through an ill-conditioned basis it can leave a residual above a row's
tolerance, so the values wait for the next phase exit. The periodic refactorization checks
the rows once per basis turnover and recomputes values found drifted, which restarts the
cycling detection (§7.8). Values the rows accept are not recomputed: a recompute can move a
var on its bound past it by a round-off amount the rows allow but its own tolerance does not,
and the phases would alternate over it (`a_refactorization_keeps_the_values_the_rows_accept`).

The phases alternate for at most `MAX_PHASE_ROUNDS = 8` rounds before a loud error. Each
round after the first cuts the primal Harris allowance a hundredfold
(`LOOP_HARRIS_REDUCTION`), since a step that ends at a var's tolerance, which the
verification's recomputation finds an ulp past, would otherwise be undone and redone round
after round; a var past its bound by more than the cut allowance admits no step toward it,
its limit zero, never negative
(`a_var_past_its_bound_beyond_the_allowance_limits_the_step_to_zero`).

### 7.6 Absorption, once per solve

When no var can enter a violated row regularly, a non-basic continuous var or slack may
enter by crossing its bound (a slack, its fixed value) by no more than the tolerance the
phase holds it to once basic (a slack's, and no more than its row's at the current values),
so a round-off-level violation that a tightly held var cannot carry goes to a term that can,
such as an equality's slack. Integer vars and fixed structural vars never absorb, as the
engine keeps them on their bounds. The absorber enters on a zero dual step, its cost shifted
by its whole reduced cost and given back when it leaves (§7.8); among the absorbers within
the Harris relaxation of the smallest ratio of reduced cost (zero for a fixed slack) to
entry, the largest entry enters, held to the pivot tolerance and the growth test as any
pivot is (`wide_lp_558_reaches_the_optimum`).

The dual objective records no absorption, so two vars could hand a violation back and forth:
a var crosses a given bound by absorbing once per solve, and a later need for that room goes
to the proof, which grants it, and to the widening
(`an_lp_whose_equality_slack_must_absorb_twice_in_a_phase_solves`,
`a_node_feasible_only_through_two_tolerances_at_once_is_solved`). The widening would reach
such a point too; absorption reaches it at once, where one term's tolerance takes the whole
violation, and keeps the bound in force.

### 7.7 Pivots, and the recommended coefficient range

The pivot tolerances are absolute in the engine's scaled units, where rows and columns are
scaled to entries near one, and grow with the updates on the factorization an entry came
through: `dual_pivot_tolerance` `1e-9`, `3e-8`, `1e-6` and `primal_pivot_tolerance` `1e-9`,
`1e-8`, `1e-7`, below ten, below twenty and from twenty updates.

- *Dual*: entries above the tolerance are candidates, and the chosen pivot is held to a
  growth test: a pivot at most `PIVOT_GROWTH_TOL = 1e-9` of the row's largest entry over the
  slacks and the vars whose bounds do not fix them (a var fixed on entry keeps the user's
  units, so its `1e17` says nothing of a genuine `1` beside it) is small, so the row is
  refined and the test run again, after which a small pivot is left out. A row with no
  candidate left is the proof's (§7.3).
- *Primal*: where the reduced costs were updated pivot by pivot since their last
  recompute, the entering var's is first recomputed from its column, `c_q - c_Bᵀ B⁻¹ a_q`
  in compensated arithmetic, and replaced by it: a var it shows no longer improving does
  not enter, and one whose value crossed zero beyond its tolerance has the data rebuilt
  (`an_entering_reduced_cost_is_checked_against_its_column`). Fresh reduced costs, from
  refined multipliers, are not checked: a column computed through the factorization is no
  better. An entry at or below the tolerance neither bounds the step nor pivots, its basic
  var's bound shifted where the step leaves it outside (§7.8). A step nothing above the
  tolerance bounds, toward an infinite bound, refines its column: two steps, and more until
  a correction converges, for up to `REFINEMENT_MAX_STEPS` while each correction is at most
  half the one before, as the proof's row (§7.3). Entries beyond their measured correction
  (the last) and residual-roundoff floor bound the step, however small.
  A nonzero entry hidden by the added floor is unresolved: it never pivots, and a column
  only such entries block is retried on a factorization renewed at a stronger threshold.
  There the column is a ray where the refinement converged and every unresolved entry, at
  its magnitude plus its error and of either sign, moves its basic var by no more than the
  room the point the phase started on, which the verification accepted, leaves it to the
  edge of the tolerance of each of its finite bounds in force (`band_edge`; a slack's value
  and tolerance its row's at that point) over the entering var's step to the magnitude taken
  for infinite: at most `2^52` of its user units (§2) plus its magnitude, the movement
  rounded up and the room down (`unresolved_entries_leave_a_ray`). Every other nonzero entry
  whose sign the refinement leaves open, of a var with a finite bound, is checked the same
  way: one within its measured correction, which the step passes as zero, and one whose
  computed sign moves its var toward an infinite bound, within its floor. The ray from that
  point then keeps those vars within their tolerances all along, wherever the phase's steps
  since left them; a phase started on values the verification did not accept takes no such
  ray. Otherwise the solve fails loudly: a genuine blocker hidden in the floor could bind
  within that range (`2^-52` per unit over `2^52` units moves its var by one, far past its
  tolerance, while round-off near `1e-32` moves it by less than `1e-16`). An exact zero of
  the refined column is not checked, nor is any entry of a column no unresolved entry blocks
  (§7.9). The floor is the measured round-off of evaluating the compensated residual,
  propagated through an approximate row of the basis inverse (`refined_col_floors`), plus
  the column's final rounding. Exact residual arithmetic keeps a genuine tiny blocker, even
  below a worst-case magnitude allowance. An unbounded verdict also requires fresh data: a
  ray found since the last rebuild is priced again after one, so its reduced cost comes from
  refined multipliers and its column through a fresh factorization, not an eta file
  (`an_unbounded_verdict_is_taken_on_a_fresh_factorization`). The working bounds may be
  perturbed or shifted then: a ray depends only on which bounds are infinite, which they
  keep, and the phase started on values the verification accepted, from which an unresolved
  entry's room is measured on the bounds in force.
- *Genuine or round-off* is decided on refined values against the error the refinement
  measured, never on a size or on the plain computation, which can be off by any factor for
  a genuine entry two nearly parallel rows leave (`1.2e-15` computed as `7.1e-15`). The primal
  column also measures the arithmetic discarded in its compensated residual and carries it
  through approximate rows of the basis inverse. An entry inside that round-off floor has
  an unresolved sign: it never pivots, and leaves a ray only where it is negligible up to
  the magnitude taken for infinite (above). If no resolved entry blocks the ray, the
  factorization is renewed at a stronger threshold; if it still cannot resolve the entry and
  the entry is not negligible, the solve returns `InternalError`. The inverse rows are
  computed in floating-point, so the floor is a numerical estimate rather than exact-zero
  certification. A genuine entry far below the tolerance, from cancellation, nearly parallel
  rows or a chain of ratios, in range or not, can be a row's only repair; the dual simplex
  takes one only as its first last resort (§7.3).
- *Agreement*: the pivot element computed through the row and through the column must agree
  to `PIVOT_AGREEMENT_TOL = 1e-7` relatively, signs included, a refined one against the
  other refined too. Else the factorization is renewed and the iteration redone, at a
  threshold raised fivefold up to `LU_STABLE_THRESHOLD = 0.5` for the rest of the solver's
  life (unless ten or more updates sat on the factorization, the likelier cause). On a fresh
  factorization at the highest threshold the dual simplex takes the column's element only if
  it is nonzero, of the row's sign and, unless refined, above the tolerance, else an
  `InternalError`. The primal simplex does not take the plain values there: two computations
  through the same factors can agree on `-3.9e-6` to six digits for an element that is zero,
  whose pivot leaves the basis singular where the factorization does not see it. The column
  is refined and judged as above, the element unresolved unless the refinement resolves it,
  and a refined element is checked against the refined row (`element_verdict`): taken where
  the two agree, where the row has it genuine (beyond the move of its second step and the
  round-off of its sum) and of the same sign, or, beside a column whose refinement converged,
  where their errors overlap (a row refined twice can stay unconverged where the column
  converges); an `InternalError` where the row has it genuine with the other sign; else
  unresolved, its error the larger of what either computation leaves open. A judgment made
  for a disputed element takes nothing unless the column's refinement converged: a row and a
  column refined alike through the same factors are the same number in exact arithmetic, so
  their agreement proves nothing. The column's element drives the step, the eta file and the
  steepest-edge updates, the row's the reduced costs.
- *The factorization*: threshold `LU_STABILITY_THRESHOLD = 0.1`, raised as above. A column
  whose eligible part is below `LU_SINGULAR_REL` of its largest transformed entry, once per
  elimination applied to it, is dependent as far as `f64` can tell: what a dependent column
  keeps is the round-off its eliminations carry into it, including what the earlier columns'
  factors left, and the bound on it grows with their number. The basis is repaired with a
  slack (§3); an ill-conditioned basis is judged by the verification of its values (§7.5).

**The recommended coefficient range** (`src/range.rs`): within every row and every column,
the largest nonzero coefficient magnitude at most `1e6` times the smallest
(`RECOMMENDED_DYNAMISM`, the six-orders advice). It is measured on the model as written,
since the scaling balances rows against columns and can widen a row to narrow another (rows
`(1, 1)` and `(1e-6, 1e6)` both end at `1e6`). Nothing outside it is refused or changed, and
every solution is checked against the model as written all the same. It draws the line of
the solver's commitment: inside it a loud error is a bug or a known limitation (§7.9), while
outside it the spread of the data can leave the simplex no pivot it can trust. Each public
call that solves (a solve, a resume, an edit) passes its `InternalError` through
`CoefficientRange::annotate`, which names the constraint (in the order added, edits
included) and the variable of the widest spread, those of them outside the range.

### 7.8 Anti-degeneracy and cycling

A dual phase works on *working costs* (`src/solver/costs.rs`), a primal phase on *working
bounds* (`src/solver/bounds.rs`). Both return to the true ones however the phase ends, and
`run_phases` verifies the values before it recomputes the reduced costs, so a primal phase
never pivots on unverified values.

- *Perturbation*: when a phase starts, the costs (dual) or the bounds of the vars that are
  not fixed (primal) move by pseudo-random amounts of about `5e-7` relative, fixed by the
  var's index so that every solve is deterministic (`perturb_costs`, `perturb_bounds`); a
  cost of `INFINITE_COST` or more stays put. A phase that starts near optimal, or that
  cleans up after another (every phase of a re-solve after the first, except phase 1 run
  again where its values fail the verification and the primal phase that follows phase
  1), is not perturbed.
- *Correction* (dual), at the start and at every rebuild: a dual infeasible reduced cost is
  removed by moving a boxed var to its other bound, or by shifting the var's cost. Shifts
  replace flips where a flip would move the point for nothing: at the start, where the
  infeasibilities were small before the perturbation; in a cleanup, where a flip can move a
  node's integer var off its branching bound into a row the phase cannot repair, and back
  (`a_cleanup_dual_phase_shifts_a_boxed_var_rather_than_flipping_it`); and at a rebuild,
  since a step leaves out the entries at or below the pivot tolerance and can leave their
  vars far dual infeasible.
- *Shifting*: a dual step that would run backwards, or an absorption, is taken as zero, the
  entering var's cost shifted and given back when it leaves; after a primal step or a
  recompute, a basic var outside its working bounds beyond its tolerance has the bound moved
  just beyond where it sits. A value a ratio test weighs that is not finite is an
  `InternalError`: it would compare false with every bound and drop out unseen.
- *Primal steps*: the Harris pass counts each basic var's allowance from where it sits; the
  leaving var goes exactly to its working bound, a var fixed in the model to its value (an
  equality's slack then holds its row as computed, and a fixed integer var the value a
  rewritten row relies on). Where it already sits past that target the step is zero, not
  backwards (`property_counterexample_where_a_step_backwards_amplified_round_off`), and the
  var leaves where it sits, at that bound; the cleanup leaves it there while it is within
  its tolerance at the current values, since moving it would push its offset through a small
  entry into the basic vars.
- *Bound flipping* (dual): the vars that can help a violated row are taken in the order the
  dual step reaches their breakpoints, in Harris groups, while the groups so far leave the
  row short; the pivot is the largest entry of the last group that has one above a tenth of
  the largest grouped entry (or above one), and the groups before it move to their other
  bound, dual feasible where they land (Maros 2003; Koberstein 2005). Flips come only with a
  positive dual step.
- *Cycling* (`src/solver/cycling.rs`): every vertex a phase reaches is hashed (a term per
  basic var and per non-basic var at its upper bound:
  `vertex_hash_makes_a_repeated_basis_change_taboo`). A basis change that leads to a visited
  vertex right after another one did is recorded as bad and made taboo until a rebuild,
  which lifts the taboos and keeps the records; a record goes once a pivot moves its row
  beyond its tolerance. A basis repair records its change back as bad (below). A drift
  check that recomputes the values, and a widening, start the detection afresh, the phase
  having reached its vertices on other values or another LP
  (`a_vertex_left_on_drifted_values_can_be_returned_to`). When a rebuild leaves only taboo
  changes and no last resort, the phase fails with an `InternalError`, naming a singular
  basis where a change leads to one.
- *Basis repair* (`factorize_at`): a dependency loses the column the factorization takes
  last, in the order of the columns' sparsity. Where that is a var with an infinite bound,
  the coefficient the dependency leaves it, genuine but below what the arithmetic resolves,
  can void every later certificate in which it points at that bound. So the basis is
  factorized again with the columns ordered by their vars' bounds (free first, then one
  finite bound, two, fixed last; Bixby 1992), and that repair is taken where it replaces as
  many columns, each a var with both bounds finite, whose coefficient counts at a bound
  whatever its sign (`an_infeasible_lp_through_a_singular_basis_is_proven_infeasible`).
  Otherwise the first repair stands: a var with an infinite bound dropped in its place
  guarantees the proof nothing for the change of path, which can end where only the taboo
  change back leads on
  (`a_basis_repair_keeps_its_drop_where_the_other_has_an_infinite_bound`), and a second
  factorization that finds another number of dependencies, none included, would keep a
  basis the first found singular, or drop more
  (`a_basis_repair_stands_where_the_ranked_factorization_finds_no_dependency`).
- *Stall bound*: every `STALL_ITERATIONS` (10,000) iterations the objective of a phase
  (dual: of the working costs) must have improved beyond round-off, or the phase fails
  loudly, so a cycle the hash misses cannot hang. The objective alone is measured, so a
  phase that progresses without improving it fails too, rarely: a zero objective started
  unperturbed, a large shift holding the objective back, a basis repair moving it.

### 7.9 Known limitations

Each limitation a model is known for is pinned by a test that passes while it stands and
fails once a change fixes it: a `#[should_panic]` test named `..._is_a_known_limitation` in
`src/tests/magnitudes.rs` (drop the attribute to keep the model as a regression test), or a
test that expects the loud error. The wide-coefficient properties split at the range: a
draw within it must solve, a draw outside it must give no wrong answer.

A group of free vars that can all shift together, such as every bus angle of a DC power
flow, is a common source of nearly dependent rows. Where its coefficients cancel only up to
rounding (a Laplacian diagonal computed as `f64` sums), a model infeasible as intended can
be exactly feasible as written, at angles near `1e14` to `1e15` where `f64` holds the rows
only within the round-off of their terms. The solve answers the model as written: `Optimal`
there, `Infeasible` where it stays infeasible, or an `InternalError`, such as the stall
among the other loud ends below; where the coefficients cancel exactly, it proves the model
`Infeasible` or ends in the `InternalError` of a dependency with no boxed var (the first
limitation below). Fixing one var of the group (a reference angle) removes the shift.

- **Nearly dependent rows** (in range). A basis the factorization finds singular whose
  repair keeps a var with an infinite bound out (no var of the dependency has both bounds
  finite, or a second factorization finds another number of dependencies) keeps its
  coefficient on that bound (§7.8). An answer reached only through such a basis, through a
  pivot on a genuine entry the refinement cannot settle, or through a proof whose
  refinement does not converge in `REFINEMENT_MAX_STEPS` steps, can end in an
  `InternalError` ("no var can repair row", from the slack basis too, or "every basis
  change left leads to a singular basis"), for infeasible and feasible models alike:
  `an_infeasible_lp_whose_dependency_has_no_boxed_var_is_a_known_limitation` and
  `a_feasible_lp_whose_dependency_has_no_boxed_var_is_a_known_limitation` (rows nearly
  parallel over a var with one finite bound and a free one). A primal column whose nonzero
  blocking entry remains unresolved after refactorization, where the refinement does not
  converge (a correction fails to halve the one before, or `REFINEMENT_MAX_STEPS` pass) or
  the entry, at its magnitude plus its error, could take its basic var, from the point the
  phase started on, past a bound by more than its tolerance before the entering var reaches
  the magnitude taken for infinite, also fails loudly ("unboundedness cannot be determined"),
  rather than pivoting on the entry or treating it as zero (§7.7):
  `a_ray_past_an_unresolved_entry_beyond_its_room_is_a_known_limitation` (an equality, its
  near twin and combinations of them, unbounded), as does a pivot element its refined row and
  refined column have with opposite signs ("through the refined row"; no model known in
  range). Conversely, a step nothing above the tolerance bounds takes a refined element its
  refined row agrees on even where the column's refinement did not converge, though the two
  agree whatever the factors' error: an element of the wrong sign, or zero, can pivot there
  (§7.7; seen only outside the range).
- **Nearly dependent rows, other loud ends** (in range). The phases can keep undoing each
  other, each primal optimum leaving a bound violated once the model's bounds replace its
  working ones and each vertex the dual phase restores leaving reduced costs dual
  infeasible, until "simplex did not reach a verified optimum in 8 phase rounds"
  (`MAX_PHASE_ROUNDS`): `an_lp_whose_phases_undo_each_other_is_a_known_limitation` (two
  nearly parallel rows over boxed vars). The dual phase can run out of basis changes that
  do not return to visited vertices where no certificate proves a violated row, "dual
  simplex cycles: every basis change left returns to visited vertices":
  `an_lp_of_equalities_agreeing_only_within_their_tolerances_is_a_known_limitation`
  (exactly dependent equalities, one right-hand side off by less than the tolerances
  absorb). A dual pivot can have an element the column of a fresh factorization at the
  highest threshold gives as zero, of the other sign than the row's or, neither refined,
  within the pivot tolerance, "dual simplex: the pivot element of var … in row … is …
  through the row and … through the column of a fresh factorization":
  `an_infeasible_lp_whose_pivot_row_and_column_disagree_is_a_known_limitation` (three
  nearly parallel rows, infeasible beyond the absolute tolerance). The dual phase can
  shift its working costs by ever larger amounts, the objective of those costs rising
  with them and then falling, until a check finds it no higher than `STALL_ITERATIONS`
  iterations before (§7.8), "dual simplex stalled: the objective did not improve in
  10000 iterations":
  `a_dc_power_flow_whose_angles_can_all_shift_together_is_a_known_limitation`
  (`src/tests/regressions.rs`, which expects the error: a DC power flow with every bus
  angle free, infeasible as written, proven `Infeasible` with bus 0's angle fixed).
- **Optimal at a numerically singular basis** (in range). Nearly dependent rows (decimal
  equalities `f64` rounds apart, near twins, nearly parallel rows) can leave the phases at a
  basis singular to `f64`, through pivots on genuine entries far below the pivot tolerance,
  which the factorization in force does not flag. Its multipliers, as large as the
  singularity is small, raise the round-off floor of every reduced cost (§7.2) until the
  dual check accepts the vertex, whose values the rows hold within the round-off of their
  terms: the solve answers `Optimal` for an unbounded model, or ends a bounded one at a point
  far from its optimum, presolve on and off:
  `an_unbounded_lp_ending_at_a_numerically_singular_basis_is_a_known_limitation` (decimal
  equalities) and
  `an_unbounded_lp_of_nearly_parallel_rows_at_a_singular_basis_is_a_known_limitation`
  (values near `4e16`). A basis whose solution settles can do the same where its
  multipliers, some `1e11` times the costs, leave a genuine improving reduced cost within the
  round-off floor of the terms it cancels from:
  `an_improving_reduced_cost_within_the_round_off_floor_of_its_terms_is_a_known_limitation`.
- **A proof that needs a non-basic coefficient within the multipliers' error** (in range).
  A non-basic var's coefficient on an infinite bound counts as zero only within the
  round-off of its sum (§7.3). A multiplier within its error counts as zero, which takes out
  what the refinement leaves of the rows whose exact multipliers are zero, but an infeasible
  model whose certificate leaves a coefficient beyond that round-off through multipliers
  beyond their error, if within what that error carries into it, is not proven, and the
  solve fails loudly ("no var can repair row", from the slack basis too):
  `a_proof_through_a_non_basic_coefficient_within_its_error_is_a_known_limitation`.
- **A genuine coefficient within the proof's zero concession** (coefficients in range).
  Nearly dependent rows can have an exactly feasible point only at very large variable
  values. A genuine coefficient within the compensated-sum allowance, or a basic column's
  estimated multiplier error after a row is dropped or zeroed, can count as zero and cause
  `Infeasible` (§7.3). The second refinement correction estimates error; it is not a
  verified componentwise enclosure. This is pinned by
  `a_feasible_lp_with_a_tiny_cofactor_is_a_known_limitation`, whose exact feasible witness
  is given algebraically in the test.
- **A point within the round-off of the room of a certificate of several rows** (in range
  too; no model known, so unpinned). Where the violated slack's row has a basic structural
  var, the proof combines rows, and its verdict on the slack and the engine's can disagree
  by more than the cut covers (§7.3): a point there is neither proven infeasible nor
  reached, and the solve fails loudly ("no var can repair row", from the slack basis too).
  Where the certificate is the slack's row alone, none is left
  (`a_node_point_within_the_round_off_of_its_rows_room_is_solved`).
- **A ray past an entry taken for zero** (outside the range). Where a primal step toward an
  infinite bound meets no unresolved entry (§7.7), an entry of its refined column within its
  measured correction counts as zero, and the sign of one beyond it is trusted without its
  round-off floor; an entry the refined column holds at exactly zero is checked on neither
  path. A genuine blocker hidden there, a coefficient far below the round-off of the others
  in its column, can make an exactly bounded model `Unbounded`:
  `a_ray_past_an_entry_within_its_measured_correction_is_a_known_limitation` (tiny genuine
  coefficients beside huge ones).
- **An objective whose terms or their sum overflow `f64`** (in range too: the range bounds
  the constraint coefficients, not the costs). Where costs times values, or their sum,
  overflow `f64`, the objective of a point cannot be evaluated, even where its exact value is
  representable: `max 1e300 x + 1e300 y` over integers in the `i32` range reaches
  `(-2147483644, 2147483647)`, whose objective is `3e300` but whose terms are some `2e309`,
  and three binaries costing `1e308` each reach `(1, 1, 1)`, whose terms are finite and whose
  sum is not.
  A node LP of the search, a candidate or an LP answer there is an `InternalError` that says
  so, never a bound or an answer whose objective is not finite:
  `a_node_whose_objective_overflows_is_an_internal_error` and
  `an_lp_answer_whose_objective_overflows_is_an_internal_error` (`src/tests/regressions.rs`),
  and `a_candidate_whose_objective_overflows_is_an_internal_error` (`src/mip/tests.rs`), which
  expect the error.

---

## 8. Error handling and robustness

| Situation | Behavior |
|---|---|
| A number of the model no solve can take (§2), a warm-start hint naming a var outside the problem or giving a value that is not finite, a row added to a solution that repeats a var or names one outside the problem, a `fix_var` value that is not finite | `InvalidOperation` from the call, before presolve and the engine (the value as given, except `±2^52` bounds promoted to `±inf` in `check_sos`, with the var's, constraint's, or non-trivial set's index) |
| A row or a bound whose magnitudes overflow `f64` in the engine's scaled units (a model far outside the recommended range) | `InternalError` where it enters the engine (`prepare_row`, `Solver::set_var_bounds`), never `Infeasible`; a presolve rewrite that overflows gives its row back as written (§7.4) |
| Root LP unbounded on a MILP or SOS problem | run a resumable zero-objective feasibility search; any integral, SOS-feasible point proves `Unbounded`, exhaustion proves `Infeasible` |
| Node LP infeasible | prune (correct: the engine returns `Infeasible` only on a proof, §7.3) |
| A violated row no var can repair and whose certificate proves nothing, after the rebuild, the taboo and the last resorts | one solve from the slack basis, then `InternalError`, never `Infeasible`; on a node LP, the search's own slack-basis retry too |
| Node LP unbounded | only numerical, the node's relaxation being bounded: the search's one slack-basis retry, then `InternalError` (§5.3) |
| A primal column blocked only by entries unresolved within residual round-off, after renewed factorization | a ray, `Unbounded` on fresh data, where the refinement converged and no such entry, at its magnitude plus its error, takes its basic var, from the point the phase started on (which the verification accepted), past a bound by more than its tolerance before the entering var reaches magnitude `2^52` (§7.7); else `InternalError` ("unboundedness cannot be determined"); never a pivot on such an entry |
| A primal pivot element whose row and column computations disagree on a fresh factorization at the highest threshold | the column refined and judged (§7.7), never a pivot on the plain values: where the column's refinement converged, the element taken where the refined row agrees with it, has it genuine with the same sign, or overlaps it within their errors, `InternalError` ("through the refined row") where the row has it genuine with the other sign; else unresolved (the row above) |
| A basis the factorization finds singular (after a pivot on an entry tiny beside its column, or loaded) | repaired: the slack of a row no pivot took replaces each dependent column (a var with both bounds finite where the factorization's choice has an infinite bound and a second factorization allows, §7.8), and the solve goes on; within a phase the change back is taboo, unless the step whose refactorization found the basis singular moved its row (§3, §7.8) |
| Basis bookkeeping found inconsistent when a singular basis is repaired (a var basic twice, or a slack's non-basic position held by another var) | panic: a bug, never repaired |
| A node LP's objective, a candidate's, or an LP answer's, that cannot be evaluated in `f64`, its terms (costs times values) or their sum overflowing | `InternalError` that says so, never a bound, an incumbent or an answer, even where the exact objective is representable (§7.9) |
| Candidate failing the guard with no integer variable or special ordered set left to branch on | `InternalError`, never force-accepted. The engine verified the point on its own rows, and with nothing to branch on every integer variable is exactly integral (one its bounds fix the engine holds on its value) and every set has no unfixed nonzero violation, where a row presolve dropped or rewrote holds as written: the failure is a reduction that did not keep the point (§5.4, §5.5b) |
| Verified state unreachable (`MAX_PHASE_ROUNDS` alternations, or a vertex whose values miss its rows through every factorization of the verification's ladder, again after the solve starts over from the slack basis) | `InternalError`, never an unverified optimum |
| Any `InternalError` of a model outside the recommended coefficient range | its message names the constraint and the variable whose coefficients span the most, those of them outside the range (§7.7) |
| A finished LP's answer misses a row presolve dropped or rewrote | the engine takes the row over and resumes from its basis (§3.1); a miss of an engine row or a bound after that is an `InternalError`: the engine holds both to the contract less the round-off of its own evaluation |
| A reduced cost the primal simplex would price or the dual ratio test would weigh, an entry of the dual ratio test's row or of the primal ratio test's column (or the value of a basic var it moves), or a steepest-edge weight, is not finite | `InternalError`: such a value would silently corrupt a verdict (a NaN compares false with every tolerance, so a NaN reduced cost could end a phase as optimal); a weight is checked before its floor, which would make a NaN finite |
| A basis of the wrong shape given to `load_basis` | `InternalError` (a bug), propagated |
| Phase-1 stall (“no entering column”) | rebuild (fresh LU + recomputed values and reduced costs, dual infeasibilities corrected) and retry once per stall; declare `Infeasible` only if the row, on fresh data, proves it (§7.3) |
| Simplex cycling: after a rebuild, every basis change left (a violated row's in the dual simplex, an entering var's in the primal) is taboo (it keeps leading to visited vertices, or to a basis the factorization found singular) | `InternalError`, never a hang, naming a singular basis when a change leads to one; on a node LP, the one slack-basis retry |
| Simplex stalled: the objective of a phase has not improved in `STALL_ITERATIONS` iterations | `InternalError`, never a hang |
| Deadline mid-LP | requeue the node unsolved, where it was in the open list; return `Interrupted` |
| Limit with no incumbent | `SolveOutcome::Interrupted`; only reason, stats, and resume are exposed |
| Search exhausted, no incumbent | `Err(Infeasible)` |
| Presolve finds the model infeasible | solve the model as written, without presolve (debug log): the engine or the search decides |
| Warm-start hint out of range or beyond the engine's scaled units, infeasible, fractional, violating a special ordered set, or limited, or its LP completion's objective overflows `f64` or the completion fails with an engine error | hint dropped (debug log), root bounds and basis restored, solve proceeds cold |
| Error while restoring the root after a warm start | propagated: it belongs to the main search |
| Edit makes the problem infeasible | `Err(Infeasible)` from the re-solve — on the *composed base problem*, never on leaf state |

The standing project policy: when something cannot be done properly, fail loudly
(`panic!`/`unreachable!` with a comment) rather than approximate — a solver's silent wrong
answer is strictly worse than its crash.

---

## 9. Testing strategy

Three rings, innermost first:

1. **Unit tests** in each module: the solver primitives (bound changes vs fresh solves,
   basis round-trips, the repair of a singular basis), driver behaviors (optimum finding,
   infeasible detection, deterministic node-limit interruption/resume, exact-exhaustion
   status), pseudocost/selection arithmetic, and each presolve reduction with the tolerance
   policy it follows (`src/presolve/`; `src/tests/presolve_api.rs` checks the reductions end to
   end through the public API, edits and resumes included). Several encode adversarially
   verified invariants (e.g. the warm-start liveness test *fails if the hint wiring is
   disconnected*).
2. **Public-API integration tests** (`src/tests/mip_api/`, `src/tests/resume.rs`):
   status semantics, panics, sign handling, edit composition, warm starts, sliced resumes
   equal unlimited solves value-for-value.
3. **The correctness suite** (`tests/suite`, `cargo test --release --test suite`) — a
   problem-based harness (`--parallel N` worker threads, one by default) where every
   answer is independently known: netlib/MIPLIB published optima, constructed instances,
   DP/brute-force oracles, plus a shadow model that re-validates every claimed solution
   (feasibility, integrality, objective consistency, and solver-soundness checks like "a
   feasible incumbent must never beat the proven optimum"). Cases are tiered **easy /
   medium / hard / xhard**; a tier flag is a cumulative upper limit (`-- --hard` runs
   easy + medium + hard). Easy + medium is the default run; CI runs the full hard tier
   with each case's supplied solve budget clamped to five minutes
   (`-- --hard --max-case-seconds 300`). This is cooperative for
   custom cases: their runner must pass the supplied budget into every solve.
   **xhard** (`-- --xhard`) holds the MILPBench
   families beyond the solver's current ceiling, on 10-minute budgets with externally
   certified results — those cases accept clean interrupts and validate returned
   incumbents. File-based cases derive their tier from the folder their instance
   lives in (`tests/suite/data/<tier>/<source>/`), so moving a file re-tiers its cases.
   Both benchmark readers are thin adapters over external dev-dependency crates —
   `mps` for MPS files, `lp_parser_rs` for CPLEX-LP files — with the semantics layer
   (integer markers, bound conventions, objective offsets) owned and documented in
   `tests/suite/mps_milp.rs` and `tests/suite/lp_format.rs`.
   The `milp/warm-restart-*` and `milp/nodelimit-steps-*` families exercise the
   restart-with-hint loop on real problems with monotone-improvement assertions.

If you change ANYTHING in the solver, the default suite tier is the first thing to run.

---

## 10. Performance characteristics and current limits

**What bound-change branching buys, structurally:** a row-based B&B adds a constraint row
per branch (matrix rebuild + LU refactorization + a new slack column at every node) and
stores solver clones per tree node. This design's per-node cost is: one bound change + a short
warm-started dual simplex (dive), or one basis refactorization (jump); per-node memory is a
basis snapshot + the bound changes its own branching adds, the rest shared with the nodes
around it (§4). Pseudocost branching uses
observed child degradation to shrink the tree while preserving the same node-state
representation.

**Known, accepted costs:** every push and pop of an open node updates the index by bound, at
a logarithm of the list's length; the best-bound jump and the (only when `mip_gap > 0`) bound
read then cost no pass over the list.
Basis snapshots per node are `num_total_vars` bytes, and a dive leaves at most one open
sibling per level, so its frontier grows linearly with its depth; basis *aging* (snapshot
every k-th depth) is the standard next step if memory becomes a concern on deep trees.

The `xhard` suite tier exercises large graph-structured MILPs that may exhaust their
solve budget before proving optimality. It accepts clean interruptions and checks
returned incumbents against the model and externally certified results. The extension
points below describe ways to improve those searches.

---

## 11. Extension points (rough order of payoff)

The current seams give root cuts and incumbent dives a specific home:

- **More presolve.** `src/presolve/` keeps the variable set and works on original
  indices (§2), so new reductions need no mapping layer — but a reduction that removed or
  aggregated variables would, and it would have to stay valid under the live pure-LP edit
  API or come with a deliberate rebuild policy. Any new reduction must be exact (keep, up
  to round-off, every point within the engine's box with its integer vars exactly integral)
  and decide against the tolerance contract the way the existing ones do (§7.4).
- **More node propagation.** The objective under the cutoff is one more row to read
  (§5.2a), with no LP behind it, where reduced-cost tightening needs the node's optimum.
  The activity of a long row is summed afresh at every read; kept up to date as bounds
  move, it would cost a term per change.
- **More reduced-cost tightening.** Children are tightened where their parent branches
  (§5.5a). Rounding the bound of a step up to the objective lattice, and tightening the root
  bounds again from the root's reduced costs each time the incumbent improves, would remove
  more values under the same claim.
- **Root cuts.** Root cut rounds belong in `initialize_root` before the first open node and
  its basis are snapshotted. Once the frontier exists, the row set must remain fixed because
  every stored basis is sized for it. Accepted cuts should use the same row-preparation
  contract as other solver rows.
- **Primal heuristics.** A bounded dive can run after a valid root or node LP. It must restore
  the search bounds/basis bookkeeping and submit a completed solver point through
  `try_adopt_incumbent(state)`; heuristic candidates receive no validation shortcut.
- **SOS1/SOS2 detection & propagation.** Explicit SOS1/SOS2 branching is implemented
  (§5.5b); automatic detection of implicit SOS structure in presolve and node-level SOS bound
  propagation remain future extensions, obeying the node-visit contracts above.
- **Basis aging / node memory** and an anti-cycling fallback remain independent
  engine/search-policy improvements; see §10.

---

## 12. Design boundaries

- Tree nodes remain plain data; live simplex machinery belongs only to `MipState::solver`.
- The open tree assumes a fixed solver row set. Any root transformation must finish before
  node bases are stored.
- Every solver-produced integer candidate goes through `try_adopt_incumbent`; user-scale
  prefilters do not replace active-solver row validation.
- `MipState::base` remains the clean user model. Search-only bounds, cuts, and transformed
  rows must not leak into the model used for public post-solve edits.
- Entry points own their time-budget policy; shared helpers may implement timing mechanics
  but must not make resume and edit budgets indistinguishable.
