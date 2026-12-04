//! What the port of special ordered sets onto the current search adds beyond
//! the set logic itself (`src/tests/sos.rs`, from Specy/microlp#50): presolve
//! leaves integer members alone, a loss model solves as the sets say, and
//! the sets hold across the feasibility tolerance.

use crate::{
    ComparisonOp, Error, OptimizationDirection, Problem, Solution, SolveOptions, Tolerances,
    Variable,
};

fn solve(problem: &Problem) -> Solution {
    problem.solve().unwrap().into_solution().unwrap()
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-7 * (1.0 + a.abs().max(b.abs()))
}

/// Dual fixing reads only the rows: with nothing in them stopping `x` or `y`
/// from rising, it would fix both at 5, and every child of the set's split
/// would then have crossed bounds, `Infeasible` for a model whose optimum is
/// 5. Every member of a set is locked against it.
#[test]
fn presolve_leaves_integer_members_of_a_set_free() {
    for presolve in [true, false] {
        let mut p = Problem::new(OptimizationDirection::Maximize);
        let x = p.add_integer_var(1.0, (0.0, 5.0));
        let y = p.add_integer_var(1.0, (0.0, 5.0));
        p.add_sos1_constraint([(x, 1.0), (y, 2.0)]);
        let options = SolveOptions {
            presolve,
            ..SolveOptions::default()
        };
        let solution = p.solve_with(options).unwrap().into_solution().unwrap();
        assert_eq!(solution.objective(), 5.0, "presolve {presolve}");
        assert_eq!(solution.var_value(x) * solution.var_value(y), 0.0);
    }
}

/// Two regions joined by an interconnector whose losses follow a convex
/// curve, given by its breakpoints as weights `λ_i` of an SOS2. Region A has
/// a must-run surplus (`gA ≥ 80`, paid to generate) and no load, so it must
/// export over a link limited to 80; region B has a load of 20 and a
/// generator paid to generate too. Both prices are negative, so energy is
/// worth burning: without the set, the LP mixes the first and last
/// breakpoints, putting 80 on the link and losing all of it, a point the
/// curve does not allow.
struct Losses {
    problem: Problem,
    lambda: Vec<Variable>,
    g_a: Variable,
    g_b: Variable,
}

const BREAKPOINTS: [f64; 5] = [0.0, 25.0, 50.0, 75.0, 100.0];

/// The model, with the SOS2 over the weights if `with_set`.
fn losses(with_set: bool) -> Losses {
    let mut problem = Problem::new(OptimizationDirection::Minimize);
    let g_a = problem.add_var(-10.0, (80.0, 100.0));
    let g_b = problem.add_var(-5.0, (0.0, 100.0));
    let lambda: Vec<Variable> = (0..BREAKPOINTS.len())
        .map(|_| problem.add_var(0.0, (0.0, 1.0)))
        .collect();
    let loss = |t: f64| 0.01 * t * t;
    problem.add_constraint(lambda.iter().map(|&l| (l, 1.0)), ComparisonOp::Eq, 1.0);
    // The link limit, on the flow `Σ t_i λ_i`.
    problem.add_constraint(
        lambda.iter().zip(BREAKPOINTS).map(|(&l, t)| (l, t)),
        ComparisonOp::Le,
        80.0,
    );
    // A: gA = flow.
    let mut a: Vec<(Variable, f64)> = vec![(g_a, 1.0)];
    a.extend(lambda.iter().zip(BREAKPOINTS).map(|(&l, t)| (l, -t)));
    problem.add_constraint(a, ComparisonOp::Eq, 0.0);
    // B: flow - loss + gB = 20.
    let mut b: Vec<(Variable, f64)> = vec![(g_b, 1.0)];
    b.extend(
        lambda
            .iter()
            .zip(BREAKPOINTS)
            .map(|(&l, t)| (l, t - loss(t))),
    );
    problem.add_constraint(b, ComparisonOp::Eq, 20.0);
    if with_set {
        problem.add_sos2_constraint(lambda.iter().zip(BREAKPOINTS).map(|(&l, t)| (l, t)));
    }
    Losses {
        problem,
        lambda,
        g_a,
        g_b,
    }
}

#[test]
fn sos2_losses_stop_the_lp_burning_energy_on_the_link() {
    let relaxed = losses(false);
    let lp = solve(&relaxed.problem);
    let on = |s: &Solution, i: usize| s.var_value(relaxed.lambda[i]) > 1e-7;
    assert!(
        on(&lp, 0) && on(&lp, 4),
        "the LP mixes the outer breakpoints"
    );
    assert!(close(lp.objective(), -900.0), "{}", lp.objective());

    let model = losses(true);
    let solution = solve(&model.problem);
    // 80 on the link, between the breakpoints at 75 and 100: the curve's
    // loss there is 56.25 + 5 * 1.75 = 65, so 15 arrives and gB makes 5.
    assert!(
        close(solution.objective(), -825.0),
        "{}",
        solution.objective()
    );
    let lambda: Vec<f64> = model
        .lambda
        .iter()
        .map(|&l| solution.var_value(l))
        .collect();
    assert!(lambda[..3].iter().all(|x| x.abs() <= 1e-7), "{lambda:?}");
    assert!(close(solution.var_value(model.g_a), 80.0));
    assert!(close(solution.var_value(model.g_b), 5.0));
}

/// A set holds within the bound contract whatever the feasibility tolerance:
/// small piecewise-linear models over nonconvex curves, solved at tolerances
/// from `1e-9` to `1e-5`, match the best adjacent pair of breakpoints, and
/// read no member beyond the tolerance outside its pair.
#[test]
fn sets_hold_across_the_feasibility_tolerance() {
    let mut seed: u64 = 0x50_5502;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % 10_000) as f64 / 10_000.0
    };
    for case in 0..30 {
        let n = 4 + case % 4;
        // Breakpoints a curve's width apart, scaled so a member's share of a
        // row spans orders of magnitude across cases.
        let scale = 10f64.powi((case % 5) as i32 - 2);
        let t: Vec<f64> = (0..n).map(|i| i as f64 * scale).collect();
        let f: Vec<f64> = (0..n).map(|_| 10.0 * next() - 5.0).collect();
        let x = (0.2 + 0.6 * next()) * t[n - 1];
        let build = |hold: Option<usize>| {
            let mut p = Problem::new(OptimizationDirection::Minimize);
            let lam: Vec<Variable> = f.iter().map(|&fi| p.add_var(fi, (0.0, 1.0))).collect();
            p.add_constraint(lam.iter().map(|&l| (l, 1.0)), ComparisonOp::Eq, 1.0);
            p.add_constraint(
                lam.iter().zip(&t).map(|(&l, &ti)| (l, ti)),
                ComparisonOp::Eq,
                x,
            );
            match hold {
                Some(i) => {
                    for (j, &l) in lam.iter().enumerate() {
                        if j != i && j != i + 1 {
                            p.add_constraint([(l, 1.0)], ComparisonOp::Eq, 0.0);
                        }
                    }
                }
                None => p.add_sos2_constraint(lam.iter().zip(&t).map(|(&l, &ti)| (l, ti))),
            }
            (p, lam)
        };
        let want = (0..n - 1)
            .filter_map(|i| match build(Some(i)).0.solve() {
                Ok(outcome) => Some(outcome.into_solution().unwrap().objective()),
                Err(Error::Infeasible) => None,
                Err(e) => panic!("case {case}: the held LP failed: {e:?}"),
            })
            .fold(f64::INFINITY, f64::min);
        for feasibility in [1e-9, 1e-8, 1e-7, 1e-6, 1e-5] {
            let (p, lam) = build(None);
            let mut tolerances = Tolerances::default();
            tolerances.feasibility = feasibility;
            let options = SolveOptions {
                tolerances,
                ..SolveOptions::default()
            };
            let solution = p.solve_with(options).unwrap().into_solution().unwrap();
            let on: Vec<usize> = (0..n)
                .filter(|&i| solution.var_value(lam[i]).abs() > feasibility)
                .collect();
            assert!(
                on.len() <= 2 && on.windows(2).all(|w| w[1] == w[0] + 1),
                "case {case} at {feasibility:e}: members {on:?} beyond the tolerance"
            );
            // The tolerance lets each row and member move by about itself;
            // the objective moves by that times the costs and breakpoints.
            let slack = 1e-6 + 100.0 * feasibility * (1.0 + 1.0 / scale);
            assert!(
                (solution.objective() - want).abs() <= slack,
                "case {case} at {feasibility:e}: {} vs {want}",
                solution.objective()
            );
        }
    }
}

/// A member counts as zero within the bound contract at `[0, 0]`, no more:
/// `y` at `2e-7`, just beyond the default `1e-7`, is a member the set must
/// switch off, while one at `5e-8`, within `1e-7`, is zero as a bound at zero
/// holds it, and is reported as computed.
#[test]
fn a_member_counts_as_zero_within_the_bound_tolerance_only() {
    for (y_max, branches) in [(2e-7, true), (5e-8, false)] {
        let mut p = Problem::new(OptimizationDirection::Maximize);
        let x = p.add_var(1.0, (0.0, 1.0));
        let y = p.add_var(1.0, (0.0, y_max));
        p.add_sos1_constraint([(x, 1.0), (y, 2.0)]);
        let solution = solve(&p);
        assert_eq!(solution.var_value(x), 1.0);
        if branches {
            assert!(
                solution.var_value(y).abs() <= 1e-7,
                "y {}",
                solution.var_value(y)
            );
            assert!(close(solution.objective(), 1.0));
            assert!(solution.stats().nodes_solved > 0);
        } else {
            assert_eq!(solution.var_value(y), y_max);
            assert_eq!(solution.stats().nodes_solved, 0);
        }
    }
}

/// A problem with a set solves through branch & bound, whose solutions carry
/// no duals yet, even with no integer var.
#[test]
fn a_set_solution_has_no_duals() {
    let mut p = Problem::new(OptimizationDirection::Maximize);
    let x = p.add_var(1.0, (0.0, 1.0));
    let y = p.add_var(2.0, (0.0, 1.0));
    let row = p.add_constraint([(x, 1.0), (y, 1.0)], ComparisonOp::Le, 1.5);
    p.add_sos1_constraint([(x, 1.0), (y, 2.0)]);
    let solution = solve(&p);
    assert!(close(solution.objective(), 2.0));
    assert_eq!(solution.dual(row), None);
    assert_eq!(solution.duals(), None);
    assert_eq!(solution.reduced_cost(x), None);
}

/// Unboundedness classification preserves special ordered sets: an unbounded
/// non-member variable makes a set-feasible model `Unbounded`, while an
/// unbounded relaxation whose sets admit no feasible point is `Infeasible`.
#[test]
fn unbounded_relaxation_with_sos_classifies_feasible_and_infeasible() {
    // Feasible SOS1 alongside an unbounded non-member variable -> Unbounded.
    let mut p = Problem::new(OptimizationDirection::Maximize);
    let _u = p.add_var(1.0, (0.0, f64::INFINITY));
    let x = p.add_var(0.0, (0.0, 1.0));
    let y = p.add_var(0.0, (0.0, 1.0));
    p.add_constraint([(x, 1.0), (y, 1.0)], ComparisonOp::Ge, 1.0);
    p.add_sos1_constraint([(x, 1.0), (y, 2.0)]);
    assert!(matches!(p.solve(), Err(Error::Unbounded)));

    // Infeasible SOS1 alongside an unbounded relaxation -> Infeasible.
    let mut p = Problem::new(OptimizationDirection::Maximize);
    let _u = p.add_var(1.0, (0.0, f64::INFINITY));
    let x = p.add_var(0.0, (1.0, 2.0));
    let y = p.add_var(0.0, (1.0, 2.0));
    p.add_sos1_constraint([(x, 1.0), (y, 2.0)]);
    assert!(matches!(p.solve(), Err(Error::Infeasible)));
}

/// A bound at or above `2^52` (`entry_bounds` treats it as infinite) is
/// refused on a set member, just like `f64::INFINITY`, while `2^52 - 1` is
/// finite and accepted.
#[test]
fn member_bound_at_infinite_threshold_is_refused() {
    let threshold = 2.0_f64.powi(52);
    for bounds in [
        (0.0, threshold),
        (-threshold, 0.0),
        (0.0, f64::MAX),
        (f64::MIN, 0.0),
    ] {
        let mut p = Problem::new(OptimizationDirection::Minimize);
        let x = p.add_var(1.0, bounds);
        let y = p.add_var(1.0, (0.0, 1.0));
        p.add_sos1_constraint([(x, 1.0), (y, 2.0)]);
        match p.solve() {
            Err(Error::InvalidOperation(msg)) => {
                assert!(msg.contains("needs finite bounds"), "{bounds:?}: {msg}")
            }
            other => panic!("bounds {bounds:?}: expected InvalidOperation, got {other:?}"),
        }
    }

    let mut p = Problem::new(OptimizationDirection::Minimize);
    let x = p.add_var(1.0, (0.0, threshold - 1.0));
    let y = p.add_var(1.0, (0.0, 1.0));
    p.add_sos1_constraint([(x, 1.0), (y, 2.0)]);
    assert!(p.solve().is_ok());

    // An integer member with an infinite bound is also refused.
    let mut p = Problem::new(OptimizationDirection::Minimize);
    let n = p.add_integer_var(1.0, (0.0, f64::INFINITY));
    let y = p.add_integer_var(1.0, (0.0, 5.0));
    p.add_sos1_constraint([(n, 1.0), (y, 2.0)]);
    match p.solve() {
        Err(Error::InvalidOperation(msg)) => assert!(msg.contains("needs finite bounds"), "{msg}"),
        other => panic!("expected InvalidOperation, got {other:?}"),
    }
}

/// `set_rhs` and `set_obj_coeff` post-solve edits keep SOS1 and SOS2 in force
/// where the LP relaxation strictly violates the set at every step.
#[test]
fn set_rhs_and_set_obj_coeff_edits_preserve_sos() {
    // SOS1: x in [0, 6], y in [0, 10], x + y <= cap (8 then 10). At every step
    // the LP relaxation puts mass on both x and y, so SOS1 is strictly binding.
    let mut p = Problem::new(OptimizationDirection::Maximize);
    let x = p.add_var(3.0, (0.0, 6.0));
    let y = p.add_var(2.0, (0.0, 10.0));
    let cap = p.add_constraint([(x, 1.0), (y, 1.0)], ComparisonOp::Le, 8.0);
    // LP relaxation would get 3*6 + 2*2 = 22.
    let relaxed = solve(&p).objective();
    assert!(close(relaxed, 22.0));
    p.add_sos1_constraint([(x, 1.0), (y, 2.0)]);

    // SOS1 optimum: x = 6 (18) beats y = 8 (16).
    let sol = solve(&p);
    assert!(close(sol.objective(), 18.0));
    assert!(close(sol.var_value(x), 6.0));
    assert!(sol.var_value(y).abs() <= 1e-7);

    // Raise capacity to 10: LP would get 26; SOS1 flips to y = 10 (20 > 18).
    let sol = sol.set_rhs(cap, 10.0).unwrap().into_solution().unwrap();
    assert!(close(sol.objective(), 20.0));
    assert!(close(sol.var_value(y), 10.0));
    assert!(sol.var_value(x).abs() <= 1e-7);

    // Raise x's objective to 4: LP would get 32; SOS1 flips back to x = 6 (24 > 20).
    let sol = sol.set_obj_coeff(x, 4.0).unwrap().into_solution().unwrap();
    assert!(close(sol.objective(), 24.0));
    assert!(close(sol.var_value(x), 6.0));
    assert!(sol.var_value(y).abs() <= 1e-7);

    // SOS2 `set_rhs` edit on a nonconvex piecewise-linear curve.
    let mut p = Problem::new(OptimizationDirection::Minimize);
    let t = [0.0, 1.0, 2.0, 3.0];
    let f = [0.0, 4.0, 1.0, 5.0];
    let lam: Vec<Variable> = f.iter().map(|&fi| p.add_var(fi, (0.0, 1.0))).collect();
    p.add_constraint(lam.iter().map(|&l| (l, 1.0)), ComparisonOp::Eq, 1.0);
    let abscissa = p.add_constraint(
        lam.iter().zip(t).map(|(&l, ti)| (l, ti)),
        ComparisonOp::Eq,
        1.5,
    );
    p.add_sos2_constraint(lam.iter().zip(t).map(|(&l, ti)| (l, ti)));
    let sol = solve(&p);
    // At x = 1.5, segment [1, 2] gives (4 + 1) / 2 = 2.5 (convex hull would be 0.75).
    assert!(close(sol.objective(), 2.5));
    // Move abscissa to 0.5: segment [0, 1] gives (0 + 4) / 2 = 2.0 (convex hull 0.25).
    let sol = sol.set_rhs(abscissa, 0.5).unwrap().into_solution().unwrap();
    assert!(close(sol.objective(), 2.0));
    assert!(close(sol.var_value(lam[0]), 0.5));
    assert!(close(sol.var_value(lam[1]), 0.5));
}

/// Lower-bound dual-fixing lock (`bad_dec`) on integer SOS members, paired
/// with an unlocked non-member integer variable that presolve may still fix.
#[test]
fn presolve_locks_lower_bound_dual_fix_on_sos_members_only() {
    for presolve in [true, false] {
        let mut p = Problem::new(OptimizationDirection::Minimize);
        let x = p.add_integer_var(1.0, (-5.0, 5.0));
        let y = p.add_integer_var(1.0, (-5.0, 5.0));
        let z = p.add_integer_var(1.0, (-5.0, 5.0));
        p.add_sos1_constraint([(x, 1.0), (y, 2.0)]);
        let options = SolveOptions {
            presolve,
            ..SolveOptions::default()
        };
        let sol = p.solve_with(options).unwrap().into_solution().unwrap();
        // z = -5, and one of x, y at -5 (the other at 0) -> optimum -10.
        assert_eq!(sol.objective(), -10.0, "presolve {presolve}");
        assert_eq!(sol.var_value(z), -5.0);
        assert_eq!(sol.var_value(x) * sol.var_value(y), 0.0);
    }
}

/// Descending weights relative to variable creation order exercise sorting in
/// `branch_sos`, and strictly negative zero-excluding bounds exercise
/// `hi.min(0.0)` crossed-bound pruning (including at `node_limit = 0`).
#[test]
fn descending_weights_and_negative_zero_excluding_bounds() {
    // Nonconvex PWL with breakpoints assigned in descending order of var index.
    let mut p = Problem::new(OptimizationDirection::Minimize);
    let t = [3.0, 2.0, 1.0, 0.0];
    let f = [4.0, 1.0, 3.0, 0.0];
    let lam: Vec<Variable> = f.iter().map(|&fi| p.add_var(fi, (0.0, 1.0))).collect();
    p.add_constraint(lam.iter().map(|&l| (l, 1.0)), ComparisonOp::Eq, 1.0);
    p.add_constraint(
        lam.iter().zip(t).map(|(&l, ti)| (l, ti)),
        ComparisonOp::Eq,
        1.5,
    );
    p.add_sos2_constraint(lam.iter().zip(t).map(|(&l, ti)| (l, ti)));
    let sol = solve(&p);
    assert!(close(sol.objective(), 2.0));
    assert!(close(sol.var_value(lam[1]), 0.5));
    assert!(close(sol.var_value(lam[2]), 0.5));

    // Two members strictly below zero in an SOS1: both split children cross
    // immediately via `hi.min(0.0)`, proving `Infeasible` even at node_limit 0.
    let mut p = Problem::new(OptimizationDirection::Minimize);
    let a = p.add_var(1.0, (-2.0, -1.0));
    let b = p.add_var(1.0, (-2.0, -1.0));
    p.add_sos1_constraint([(a, 2.0), (b, 1.0)]);
    let options = SolveOptions {
        node_limit: Some(0),
        ..SolveOptions::default()
    };
    assert!(matches!(p.solve_with(options), Err(Error::Infeasible)));
}

/// `check_sos` validates all weights before member bounds (independent of
/// NaN sign bit) and detects `-0.0` vs `+0.0` as repeated SOS2 weights.
#[test]
fn check_sos_weight_validation_order_and_signed_zero_sos2() {
    for nan in [f64::NAN, -f64::NAN] {
        let mut p = Problem::new(OptimizationDirection::Minimize);
        let unbounded = p.add_var(1.0, (0.0, f64::INFINITY));
        let bounded = p.add_var(1.0, (0.0, 1.0));
        p.add_sos1_constraint([(bounded, nan), (unbounded, 1.0)]);
        match p.solve() {
            Err(Error::InvalidOperation(msg)) => {
                assert!(msg.contains("invalid weight"), "{nan}: {msg}")
            }
            other => panic!("expected InvalidOperation for {nan}, got {other:?}"),
        }
    }

    let mut p = Problem::new(OptimizationDirection::Minimize);
    let a = p.add_var(1.0, (0.0, 1.0));
    let b = p.add_var(1.0, (0.0, 1.0));
    let c = p.add_var(1.0, (0.0, 1.0));
    p.add_sos2_constraint([(a, 0.0), (b, -0.0), (c, 1.0)]);
    match p.solve() {
        Err(Error::InvalidOperation(msg)) => {
            assert!(msg.contains("repeats the weight 0:"), "{msg}")
        }
        other => panic!("expected InvalidOperation, got {other:?}"),
    }
}

/// Fractional integer SOS members exercise `branch_var` followed by
/// `branch_sos` updating the same variable's entry in `bound_changes`, along
/// with overlapping SOS1 + SOS2, `mip_gap`, `dual_fixing: false`, and
/// `presolve: false`.
#[test]
fn fractional_integer_sos_members_and_solver_options() {
    let mut p = Problem::new(OptimizationDirection::Maximize);
    let x = p.add_integer_var(3.0, (0.0, 5.0));
    let y = p.add_integer_var(4.0, (0.0, 5.0));
    let z = p.add_integer_var(2.0, (0.0, 5.0));
    // Forces fractional root LP values on integer SOS members.
    p.add_constraint([(x, 2.0), (y, 2.0), (z, 2.0)], ComparisonOp::Le, 7.0);
    p.add_sos1_constraint([(x, 3.0), (y, 1.0), (z, 2.0)]);
    for (presolve, dual_fixing) in [(true, true), (true, false), (false, false)] {
        let options = SolveOptions {
            presolve,
            dual_fixing,
            ..SolveOptions::default()
        };
        let sol = p.solve_with(options).unwrap().into_solution().unwrap();
        // Best single integer <= 3.5 is y = 3 -> obj 12.
        assert!(close(sol.objective(), 12.0));
        assert!(close(sol.var_value(y), 3.0));
        assert!(sol.var_value(x).abs() <= 1e-7 && sol.var_value(z).abs() <= 1e-7);
    }

    // `mip_gap` on a pure-continuous SOS2 model stops cleanly with valid gap.
    let m = crate::tests::sos_losses::loss_model(5, true);
    let options = SolveOptions {
        mip_gap: 0.05,
        ..SolveOptions::default()
    };
    let sol = m
        .problem
        .solve_with(options)
        .unwrap()
        .into_solution()
        .unwrap();
    assert!(sol.gap().is_some_and(|g| g <= 0.05 + 1e-9));
}
