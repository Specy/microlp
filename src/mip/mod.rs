//! Branch & bound driver for mixed-integer problems.
//!
//! Owns exactly one [`Solver`] per search. Branching changes variable bounds in
//! place.
//!
//! This file builds a search from a [`Problem`], starts, resumes and re-edits
//! it, and judges a candidate against the user's rows. [`options`] holds the
//! public option and report types, [`state`] the resumable [`MipState`],
//! [`search`] the node loop, [`lattice`] the values the objective takes at
//! integral points, [`propagate`] the bounds a node's rows imply,
//! [`reduced_costs`] those its reduced costs tighten, and [`branching`],
//! [`node`] and [`params`] the pseudocosts, tree nodes and constants.

pub(crate) mod branching;
mod lattice;
pub(crate) mod node;
mod options;
pub(crate) mod params;
mod propagate;
mod reduced_costs;
mod search;
pub(crate) mod sos;
mod state;

pub use options::{
    ResumeOptions, SolutionStatus, SolveOptions, Stats, TerminationReason, Tolerances,
};
pub(crate) use state::{MipRun, MipState};

use crate::solver::{deadline_after, Solver};
use crate::{Error, OptimizationDirection, Problem, VarDomain, Variable};
use lattice::ObjectiveLattice;
use search::search_loop;
use std::collections::BTreeMap;
use web_time::Instant;

fn build_state(problem: &Problem, options: SolveOptions) -> Result<MipState, Error> {
    let deadline = deadline_after(Instant::now(), options.time_limit);
    // Presolve what the search solves; `state.base` stays the user's problem,
    // so post-solve edits keep composing against it. The presolved bounds
    // become the root bounds. Dual fixing can exclude a feasible point, so a
    // warm-start hint disables it, as does `SolveOptions::dual_fixing`. It
    // reads only the rows, which do not hold a special ordered set: an
    // integer member nothing in the rows stops would be fixed at a nonzero
    // bound, two in one SOS1 contradicting it. So every member is locked in
    // both directions, and dual fixing leaves it alone; the other vars keep
    // it, since fixing a non-member cannot break a set.
    let set_members: Vec<usize> = problem
        .sos
        .iter()
        .flat_map(|set| set.members.iter().copied())
        .collect();
    let presolved = if options.presolve {
        crate::presolve::reduced_model(crate::presolve::presolve_with_locks(
            &problem.obj_coeffs,
            &problem.var_mins,
            &problem.var_maxs,
            &problem.constraints,
            &problem.var_domains,
            crate::presolve::Mode::Mip,
            options.tolerances.feasibility,
            options.int_tol,
            options.dual_fixing && options.warm_start.is_none(),
            &set_members,
        ))?
    } else {
        None
    };
    let (var_mins, var_maxs, constraints) = match &presolved {
        Some(p) => (&p.var_mins[..], &p.var_maxs[..], &p.constraints[..]),
        None => (
            &problem.var_mins[..],
            &problem.var_maxs[..],
            &problem.constraints[..],
        ),
    };
    let mut solver = Solver::try_new(
        &problem.obj_coeffs,
        var_mins,
        var_maxs,
        constraints,
        &problem.var_domains,
        deadline,
        options.tolerances.feasibility,
    )?;
    let root_bounds: Vec<(f64, f64)> = var_mins
        .iter()
        .zip(var_maxs)
        .map(|(&lo, &hi)| (lo, hi))
        .collect();
    // Over the rows the engine holds, presolve's where it reduced the model.
    let propagator = propagate::Propagator::new(
        &root_bounds,
        constraints,
        &problem.var_domains,
        options.tolerances.feasibility,
    );
    let objective_lattice = ObjectiveLattice::of(
        &problem.obj_coeffs,
        var_mins,
        var_maxs,
        &problem.var_domains,
        options.tolerances.feasibility,
    );
    // Incumbents are held to the rows as written, the ones presolve dropped
    // or rewrote included (the guard checks them through the solver).
    if let Some(presolved) = presolved {
        solver.set_presolved_rows(
            &presolved.kept_rows,
            presolved.validation_rows,
            problem.constraints.len(),
        );
    }
    let pseudocosts = branching::PseudoCosts::new(&problem.obj_coeffs, problem.obj_coeffs.len());
    Ok(MipState {
        solver,
        root_bounds,
        applied: Vec::new(),
        propagator,
        open: node::OpenNodes::default(),
        diving: false,
        incumbent: None,
        node_seq: 0,
        last_solved_id: None,
        root_solved: false,
        stats: Stats::default(),
        options,
        deadline,
        direction: problem.direction,
        objective_lattice,
        pseudocosts,
        base: problem.clone(),
        fixed: BTreeMap::new(),
        classifying_unbounded: false,
    })
}

/// Replace a state whose original relaxation is unbounded with a
/// zero-objective integer-feasibility search. For a rational MILP, one
/// integer-feasible point plus the original relaxation ray proves
/// unboundedness; exhausting this search proves integer infeasibility.
fn begin_unbounded_classification(state: &mut MipState) -> Result<(), Error> {
    let base = state.base.clone();
    let fixed = state.fixed.clone();
    let mut feasibility = effective_problem(&base, &fixed);
    feasibility.obj_coeffs.fill(0.0);

    let deadline = state.deadline;
    let elapsed = state.stats.elapsed;
    let lp_iterations = state.solver.lp_iterations;
    let mut replacement = build_state(&feasibility, state.options.clone())?;
    replacement.deadline = deadline;
    replacement.solver.deadline = deadline;
    replacement.solver.lp_iterations = lp_iterations;
    replacement.stats.elapsed = elapsed;
    replacement.base = base;
    replacement.fixed = fixed;
    replacement.classifying_unbounded = true;
    *state = replacement;
    Ok(())
}

fn resume_or_classify(state: &mut MipState) -> Result<TerminationReason, Error> {
    match resume_run_with_deadline(state) {
        Err(Error::Unbounded) if !state.classifying_unbounded => {
            begin_unbounded_classification(state)?;
            resume_run_with_deadline(state)
        }
        result => result,
    }
}

/// Build the search state for `problem` and run it under `options`.
pub(crate) fn run(problem: &Problem, options: SolveOptions) -> Result<MipRun, Error> {
    let mut state = build_state(problem, options)?;
    let reason = resume_or_classify(&mut state)?;
    Ok(MipRun { reason, state })
}

/// `base` with the fix_var overlay applied to the variable bounds.
pub(crate) fn effective_problem(base: &Problem, fixed: &BTreeMap<usize, f64>) -> Problem {
    let mut p = base.clone();
    for (&v, &val) in fixed {
        p.var_mins[v] = val;
        p.var_maxs[v] = val;
    }
    p
}

/// Whether `values` (user units) meet the model's `bounds` within the
/// contract of the absolute tolerance `feasibility`, and every integer var's
/// lies within `integrality` of an integer. One its bounds fix (the search,
/// an edit) needs no exception: the engine holds it exactly at its value.
pub(crate) fn candidate_variables_feasible(
    values: &[f64],
    domains: &[VarDomain],
    feasibility: f64,
    integrality: f64,
    mut bounds: impl FnMut(usize) -> (f64, f64),
) -> bool {
    if values.len() != domains.len() {
        return false;
    }
    values.iter().enumerate().all(|(v, &value)| {
        let (lo, hi) = bounds(v);
        // The contract on a bound: the same check as the engine's and the LP
        // path's.
        value.is_finite()
            && lo <= hi
            && !crate::solver::outside_bounds(value, lo, hi, feasibility)
            && (!matches!(domains[v], VarDomain::Integer | VarDomain::Boolean)
                || (value - value.round()).abs() <= integrality)
    })
}

/// Cheap feasibility check of a value vector against base + fixes: bounds,
/// domains (integral within `int_tol`), and every user-scale constraint row,
/// under the boundary's contract ([`crate::solver::row_violation`]). The
/// bounds are those `Problem` stores (a bound from 2^52 on is infinite,
/// [`crate::solver::entry_bounds`]), so an incumbent the engine found beyond
/// such a bound survives an edit. This is a warm-start prefilter; adoption
/// re-validates the candidate through the active solver.
pub(crate) fn incumbent_feasible(
    base: &Problem,
    fixed: &BTreeMap<usize, f64>,
    values: &[f64],
    tolerances: &Tolerances,
    int_tol: f64,
) -> bool {
    let feasibility = tolerances.feasibility;
    candidate_variables_feasible(values, &base.var_domains, feasibility, int_tol, |v| {
        fixed
            .get(&v)
            .map_or((base.var_mins[v], base.var_maxs[v]), |&value| {
                (value, value)
            })
    }) && sos::values_satisfy(&base.sos, values, feasibility)
        && base.constraints.iter().all(|(coeffs, op, rhs)| {
            crate::solver::row_violation(coeffs, *op, *rhs, |v| values[v], tolerances.feasibility)
                .is_none()
        })
}

/// After a user edit: drop the open tree, carry the incumbent as a warm-start
/// hint when it survives the edit, and re-run the search on base + fixes.
/// The fresh run gets the state's original options (incl. a fresh time budget).
pub(crate) fn reedit_and_resolve(state: Box<MipState>) -> Result<MipRun, Error> {
    let MipState {
        base,
        fixed,
        incumbent,
        mut options,
        ..
    } = *state;

    options.warm_start = incumbent
        .filter(|inc| {
            incumbent_feasible(
                &base,
                &fixed,
                &inc.values,
                &options.tolerances,
                options.int_tol,
            )
        })
        .map(|inc| {
            inc.values
                .iter()
                .enumerate()
                .map(|(v, &val)| (Variable(v), val))
                .collect()
        });

    let effective = effective_problem(&base, &fixed);
    let mut run = run(&effective, options)?;
    // `run` cloned `effective` as its base; restore the true base/fixed split so
    // later edits keep composing against the user's problem.
    run.state.base = base;
    run.state.fixed = fixed;
    Ok(run)
}

/// Continue a paused search with fresh per-call budgets and options.
pub(crate) fn resume_run(
    state: &mut MipState,
    options: ResumeOptions,
) -> Result<TerminationReason, Error> {
    options.validate()?;
    state.deadline = deadline_after(Instant::now(), options.time_limit);
    state.options.time_limit = options.time_limit;
    state.options.node_limit = options.node_limit;
    state.options.mip_gap = options.mip_gap.unwrap_or(0.0);
    resume_or_classify(state)
}

fn resume_run_with_deadline(state: &mut MipState) -> Result<TerminationReason, Error> {
    let started = Instant::now();
    let res = search_loop(state);
    state.stats.elapsed += started.elapsed();
    state.stats.lp_iterations = state.solver.lp_iterations;
    fill_bound_stats(state);
    res
}

/// Best proven lower bound (internal space) on the optimum: the min over open-node
/// bounds and the incumbent. `None` while nothing is known (no nodes, no incumbent).
/// Only valid BETWEEN nodes (a popped node's subtree is otherwise unaccounted).
pub(crate) fn global_bound_internal(state: &MipState) -> Option<f64> {
    if !state.root_solved {
        return None;
    }
    let open_min = state.open.min_bound().unwrap_or(f64::INFINITY);
    match (&state.incumbent, state.open.is_empty()) {
        (Some(inc), true) => Some(inc.objective), // proof complete
        (Some(inc), false) => Some(open_min.min(inc.objective)),
        (None, false) => Some(open_min),
        (None, true) => None,
    }
}

/// Relative gap between incumbent and bound, internal space (0.0 when they meet).
pub(crate) fn relative_gap(incumbent_obj: f64, bound: f64) -> f64 {
    (incumbent_obj - bound).max(0.0) / incumbent_obj.abs().max(params::GAP_DENOM_GUARD)
}

fn to_user_space(direction: OptimizationDirection, internal: f64) -> f64 {
    match direction {
        OptimizationDirection::Minimize => internal,
        OptimizationDirection::Maximize => -internal,
    }
}

pub(crate) fn fill_bound_stats(state: &mut MipState) {
    if state.classifying_unbounded {
        state.stats.best_bound = None;
        state.stats.gap = None;
        return;
    }
    let bound = global_bound_internal(state);
    state.stats.best_bound = bound.map(|b| to_user_space(state.direction, b));
    state.stats.gap = match (&state.incumbent, bound) {
        (Some(inc), Some(b)) => Some(relative_gap(inc.objective, b)),
        _ => None,
    };
}

/// Prune threshold: a node whose lower bound is ≥ this cannot improve the incumbent.
pub(crate) fn cutoff(incumbent_obj: f64, prune_epsilon: f64) -> f64 {
    incumbent_obj - f64::max(prune_epsilon, prune_epsilon * incumbent_obj.abs())
}

/// Whether a node whose LP bound is `bound` (internal space) cannot improve
/// the incumbent: its bound reaches the cutoff, or, where the objective lies
/// on a lattice, the integral bound of `lattice_bound` does, its bound less
/// what the dual tolerance leaves a point to gain (`MipState::lattice_bound`),
/// so that no exactly integral point of the node beats the incumbent by more
/// than the pruning epsilon.
pub(crate) fn dominated(state: &MipState, bound: f64, lattice_bound: f64) -> bool {
    let Some(incumbent) = &state.incumbent else {
        return false;
    };
    let cutoff = cutoff(incumbent.objective, state.options.tolerances.prune_epsilon);
    bound >= cutoff
        || state
            .objective_lattice
            .is_some_and(|lattice| lattice.integral_bound(lattice_bound) >= cutoff)
}

#[cfg(test)]
mod tests;
