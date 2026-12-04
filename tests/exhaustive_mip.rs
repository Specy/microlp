use microlp::{
    ComparisonOp, Error, OptimizationDirection, Problem, ResumeOptions, SolutionStatus,
    SolveOptions, SolveOutcome, Variable,
};

fn expect_solution(outcome: SolveOutcome) -> microlp::Solution {
    outcome
        .into_solution()
        .expect("an unlimited bounded feasible solve must return a solution")
}

/// The distance from an integer within which a solve reports an integer
/// var's value (`SolveOptions::int_tol`): values are reported as computed, so
/// an optimum's objective lies within it times the costs of the enumeration's.
fn int_tol() -> f64 {
    SolveOptions::default().int_tol
}

#[derive(Clone, Copy, Debug)]
struct Row {
    coeffs: [i32; 4],
    op: ComparisonOp,
    rhs: i32,
    scale: f64,
}

#[derive(Clone, Debug)]
struct Case {
    n: usize,
    lo: [i32; 4],
    hi: [i32; 4],
    objective: [i32; 4],
    rows: Vec<Row>,
}

#[derive(Clone, Debug)]
struct MixedCase {
    n_int: usize,
    lo: [i32; 3],
    hi: [i32; 3],
    real_lo: f64,
    real_hi: f64,
    objective: [i32; 4],
    rows: Vec<Row>,
}

#[derive(Clone, Copy)]
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 32) as u32
    }

    fn range(&mut self, lo: i32, hi: i32) -> i32 {
        lo + (self.next() % (hi - lo + 1) as u32) as i32
    }
}

fn generated_case(seed: u64) -> Case {
    let mut rng = Lcg(seed ^ 0xa076_1d64_78bd_642f);
    let n = rng.range(1, 4) as usize;
    let mut lo = [0; 4];
    let mut hi = [0; 4];
    let mut objective = [0; 4];
    for v in 0..n {
        lo[v] = rng.range(-3, 1);
        hi[v] = rng.range(lo[v], 3);
        objective[v] = rng.range(-9, 9);
    }
    if objective[..n].iter().all(|&c| c == 0) {
        objective[0] = 1;
    }

    let row_count = rng.range(0, 7) as usize;
    let mut rows = Vec::with_capacity(row_count);
    for _ in 0..row_count {
        let mut coeffs = [0; 4];
        for coeff in &mut coeffs[..n] {
            *coeff = rng.range(-7, 7);
        }
        if coeffs[..n].iter().all(|&c| c == 0) {
            coeffs[rng.range(0, n as i32 - 1) as usize] = 1;
        }
        let op = match rng.next() % 5 {
            0 => ComparisonOp::Eq,
            1 | 2 => ComparisonOp::Le,
            _ => ComparisonOp::Ge,
        };
        let scale = match rng.next() % 5 {
            0 => 1e-6,
            1 => 1e6,
            _ => 1.0,
        };
        rows.push(Row {
            coeffs,
            op,
            rhs: rng.range(-20, 20),
            scale,
        });
    }
    Case {
        n,
        lo,
        hi,
        objective,
        rows,
    }
}

fn generated_mixed_case(seed: u64) -> MixedCase {
    let mut rng = Lcg(seed ^ 0xe703_7ed1_a0b4_28db);
    let n_int = rng.range(1, 3) as usize;
    let mut lo = [0; 3];
    let mut hi = [0; 3];
    let mut objective = [0; 4];
    for v in 0..n_int {
        lo[v] = rng.range(-2, 0);
        hi[v] = rng.range(lo[v], 2);
        objective[v] = rng.range(-6, 6);
    }
    objective[n_int] = rng.range(-6, 6);
    if objective[..=n_int].iter().all(|&c| c == 0) {
        objective[n_int] = 1;
    }

    let mut rows = Vec::new();
    for _ in 0..rng.range(0, 6) {
        let mut coeffs = [0; 4];
        for coeff in &mut coeffs[..=n_int] {
            *coeff = rng.range(-6, 6);
        }
        if coeffs[..=n_int].iter().all(|&c| c == 0) {
            coeffs[n_int] = 1;
        }
        rows.push(Row {
            coeffs,
            op: match rng.next() % 5 {
                0 => ComparisonOp::Eq,
                1 | 2 => ComparisonOp::Le,
                _ => ComparisonOp::Ge,
            },
            rhs: rng.range(-15, 15),
            scale: match rng.next() % 5 {
                0 => 1e-6,
                1 => 1e6,
                _ => 1.0,
            },
        });
    }
    MixedCase {
        n_int,
        lo,
        hi,
        real_lo: -3.0,
        real_hi: 3.0,
        objective,
        rows,
    }
}

fn build_problem(
    case: &Case,
    warm_start: Option<&[i32; 4]>,
) -> (Problem, Vec<Variable>, SolveOptions) {
    let mut problem = Problem::new(OptimizationDirection::Minimize);
    let vars: Vec<_> = (0..case.n)
        .map(|v| {
            problem.add_integer_var(
                case.objective[v] as f64,
                (f64::from(case.lo[v]), f64::from(case.hi[v])),
            )
        })
        .collect();
    for row in &case.rows {
        problem.add_constraint(
            (0..case.n).map(|v| (vars[v], row.coeffs[v] as f64 * row.scale)),
            row.op,
            row.rhs as f64 * row.scale,
        );
    }
    let mut options = SolveOptions::default();
    options.warm_start = warm_start.map(|values| {
        vars.iter()
            .enumerate()
            .map(|(v, &var)| (var, values[v] as f64))
            .collect::<Vec<(Variable, f64)>>()
    });
    (problem, vars, options)
}

fn row_holds(row: &Row, values: &[i32; 4], n: usize) -> bool {
    let lhs: i64 = (0..n)
        .map(|v| i64::from(row.coeffs[v]) * i64::from(values[v]))
        .sum();
    match row.op {
        ComparisonOp::Eq => lhs == i64::from(row.rhs),
        ComparisonOp::Le => lhs <= i64::from(row.rhs),
        ComparisonOp::Ge => lhs >= i64::from(row.rhs),
    }
}

fn brute_force(case: &Case) -> Option<(i64, [i32; 4])> {
    fn visit(case: &Case, v: usize, values: &mut [i32; 4], best: &mut Option<(i64, [i32; 4])>) {
        if v < case.n {
            for value in case.lo[v]..=case.hi[v] {
                values[v] = value;
                visit(case, v + 1, values, best);
            }
            return;
        }
        if !case.rows.iter().all(|row| row_holds(row, values, case.n)) {
            return;
        }
        let objective: i64 = (0..case.n)
            .map(|i| i64::from(case.objective[i]) * i64::from(values[i]))
            .sum();
        if best
            .as_ref()
            .is_none_or(|(incumbent, _)| objective < *incumbent)
        {
            *best = Some((objective, *values));
        }
    }

    let mut best = None;
    visit(case, 0, &mut [0; 4], &mut best);
    best
}

fn mixed_oracle(case: &MixedCase) -> Option<(f64, [i32; 3], f64)> {
    fn visit(
        case: &MixedCase,
        v: usize,
        ints: &mut [i32; 3],
        best: &mut Option<(f64, [i32; 3], f64)>,
    ) {
        if v < case.n_int {
            for value in case.lo[v]..=case.hi[v] {
                ints[v] = value;
                visit(case, v + 1, ints, best);
            }
            return;
        }

        let mut lo = case.real_lo;
        let mut hi = case.real_hi;
        for row in &case.rows {
            let fixed_lhs: i64 = (0..case.n_int)
                .map(|i| i64::from(row.coeffs[i]) * i64::from(ints[i]))
                .sum();
            let rhs = f64::from(row.rhs) - fixed_lhs as f64;
            let coeff = f64::from(row.coeffs[case.n_int]);
            if coeff == 0.0 {
                let feasible = match row.op {
                    ComparisonOp::Eq => rhs == 0.0,
                    ComparisonOp::Le => 0.0 <= rhs,
                    ComparisonOp::Ge => 0.0 >= rhs,
                };
                if !feasible {
                    return;
                }
                continue;
            }
            let boundary = rhs / coeff;
            match row.op {
                ComparisonOp::Eq => {
                    lo = lo.max(boundary);
                    hi = hi.min(boundary);
                }
                ComparisonOp::Le if coeff > 0.0 => hi = hi.min(boundary),
                ComparisonOp::Le => lo = lo.max(boundary),
                ComparisonOp::Ge if coeff > 0.0 => lo = lo.max(boundary),
                ComparisonOp::Ge => hi = hi.min(boundary),
            }
        }
        if lo > hi + 1e-12 {
            return;
        }
        let real = if case.objective[case.n_int] >= 0 {
            lo
        } else {
            hi
        };
        let objective = (0..case.n_int)
            .map(|i| f64::from(case.objective[i]) * f64::from(ints[i]))
            .sum::<f64>()
            + f64::from(case.objective[case.n_int]) * real;
        if best
            .as_ref()
            .is_none_or(|(incumbent, _, _)| objective < *incumbent - 1e-10)
        {
            *best = Some((objective, *ints, real));
        }
    }

    let mut best = None;
    visit(case, 0, &mut [0; 3], &mut best);
    best
}

/// How far the objective of `case` moves per unit its integer vars lie off
/// their integers: their costs, and the real var's cost times the most the
/// integer terms of a row move the real var (whose entry, an integer, is at
/// least one where it is not zero).
fn mixed_objective_reach(case: &MixedCase) -> f64 {
    let n = case.n_int;
    let costs: f64 = case.objective[..n]
        .iter()
        .map(|&c| f64::from(c).abs())
        .sum();
    let reach = case
        .rows
        .iter()
        .map(|row| {
            row.coeffs[..n]
                .iter()
                .map(|&a| f64::from(a).abs())
                .sum::<f64>()
        })
        .fold(0.0, f64::max);
    costs + f64::from(case.objective[n]).abs() * reach
}

fn build_mixed_problem(case: &MixedCase) -> (Problem, Vec<Variable>) {
    let mut problem = Problem::new(OptimizationDirection::Minimize);
    let mut vars: Vec<_> = (0..case.n_int)
        .map(|v| {
            problem.add_integer_var(
                f64::from(case.objective[v]),
                (f64::from(case.lo[v]), f64::from(case.hi[v])),
            )
        })
        .collect();
    vars.push(problem.add_var(
        f64::from(case.objective[case.n_int]),
        (case.real_lo, case.real_hi),
    ));
    for row in &case.rows {
        problem.add_constraint(
            (0..=case.n_int).map(|v| (vars[v], f64::from(row.coeffs[v]) * row.scale)),
            row.op,
            f64::from(row.rhs) * row.scale,
        );
    }
    (problem, vars)
}

fn assert_solution(
    case: &Case,
    vars: &[Variable],
    seed: u64,
    expected: i64,
    solution: &microlp::Solution,
) {
    assert_eq!(
        solution.status(),
        SolutionStatus::Optimal,
        "seed {seed}: {case:?}"
    );
    let costs: f64 = case.objective[..case.n]
        .iter()
        .map(|&c| f64::from(c).abs())
        .sum();
    assert!(
        (solution.objective() - expected as f64).abs() < 1e-7 + int_tol() * costs,
        "seed {seed}: objective {}, expected {expected}; {case:?}",
        solution.objective()
    );
    let mut values = [0; 4];
    for (v, value) in values.iter_mut().enumerate().take(case.n) {
        let x = solution.var_value(vars[v]);
        assert!(
            (x - x.round()).abs() <= int_tol(),
            "seed {seed}: x{v} = {x} is not integral within int_tol; {case:?}"
        );
        *value = x.round() as i32;
    }
    assert!(
        case.rows.iter().all(|row| row_holds(row, &values, case.n)),
        "seed {seed}: solver returned infeasible values {values:?}; {case:?}"
    );
}

#[test]
fn bounded_integer_models_match_exhaustive_enumeration() {
    // How many of the searches sliced by the node limit were interrupted.
    let mut resumed_searches = 0;
    for seed in 0..50_000 {
        let case = generated_case(seed);
        let expected = brute_force(&case);
        let (problem, vars, _) = build_problem(&case, None);
        match (expected, problem.solve()) {
            (None, Err(Error::Infeasible)) => {}
            (None, other) => panic!("seed {seed}: expected infeasible, got {other:?}; {case:?}"),
            (Some((objective, values)), Ok(outcome)) => {
                let solution = expect_solution(outcome);
                assert_solution(&case, &vars, seed, objective, &solution);
                let cold_values: Vec<_> = vars
                    .iter()
                    .map(|&var| solution.var_value(var).round())
                    .collect();

                if seed % 10 == 0 {
                    let (hinted_problem, hinted_vars, options) =
                        build_problem(&case, Some(&values));
                    let hinted = expect_solution(
                        hinted_problem.solve_with(options).unwrap_or_else(|error| {
                            panic!("seed {seed}: valid warm start failed: {error}; {case:?}")
                        }),
                    );
                    assert_solution(&case, &hinted_vars, seed, objective, &hinted);
                }

                if seed % 25 == 0 {
                    // The root alone, then one node a call: every search the
                    // root does not end resumes, the first time with new
                    // options, then with those, and must end on the point of
                    // the search solved at once.
                    let mut options = SolveOptions::default();
                    options.node_limit = Some(0);
                    let mut resumed = problem.solve_with(options).unwrap_or_else(|error| {
                        panic!("seed {seed}: node-limited solve failed: {error}; {case:?}")
                    });
                    if !resumed.is_optimal() {
                        resumed_searches += 1;
                        let mut one_node = ResumeOptions::default();
                        one_node.node_limit = Some(1);
                        resumed = resumed.resume_with(one_node).unwrap_or_else(|error| {
                            panic!("seed {seed}: resume failed: {error}; {case:?}")
                        });
                    }
                    for _ in 0..10_000 {
                        if resumed.is_optimal() {
                            break;
                        }
                        resumed = resumed.resume().unwrap_or_else(|error| {
                            panic!("seed {seed}: resume failed: {error}; {case:?}")
                        });
                    }
                    let resumed = expect_solution(resumed);
                    assert_solution(&case, &vars, seed, objective, &resumed);
                    let resumed_values: Vec<_> = vars
                        .iter()
                        .map(|&var| resumed.var_value(var).round())
                        .collect();
                    assert_eq!(
                        resumed_values, cold_values,
                        "seed {seed}: resumed solve selected a different optimum; {case:?}"
                    );
                }
            }
            (Some(expected), other) => {
                panic!("seed {seed}: expected {expected:?}, got {other:?}; {case:?}")
            }
        }
    }
    // Most searches end at their root; enough others must resume for the
    // comparison above to test resumes.
    assert!(
        resumed_searches >= 20,
        "only {resumed_searches} sliced searches were interrupted"
    );
}

/// The integer models with their costs times `step`, maximized when
/// `maximize`, beside a continuous var fixed at `0.7` with a cost of `0.3`:
/// the objective takes the values `0.21 + k * step` at the integral points.
/// Returns the problem and the integer vars.
fn build_lattice_problem(case: &Case, step: f64, maximize: bool) -> (Problem, Vec<Variable>) {
    let direction = if maximize {
        OptimizationDirection::Maximize
    } else {
        OptimizationDirection::Minimize
    };
    let mut problem = Problem::new(direction);
    let vars: Vec<_> = (0..case.n)
        .map(|v| {
            problem.add_integer_var(
                f64::from(case.objective[v]) * step,
                (f64::from(case.lo[v]), f64::from(case.hi[v])),
            )
        })
        .collect();
    problem.add_var(0.3, (0.7, 0.7));
    for row in &case.rows {
        problem.add_constraint(
            (0..case.n).map(|v| (vars[v], f64::from(row.coeffs[v]) * row.scale)),
            row.op,
            f64::from(row.rhs) * row.scale,
        );
    }
    (problem, vars)
}

/// The search rounds a node's bound up to the values the objective takes at
/// integral points: with a step other than one, an offset from a fixed var
/// and either direction, presolve on and off, the optimum is still the
/// enumeration's.
#[test]
fn objectives_on_a_lattice_match_exhaustive_enumeration() {
    const STEPS: [f64; 5] = [2.0, 0.5, 3.0, 0.25, 6.0];
    for seed in 0..20_000u64 {
        let case = generated_case(seed ^ 0x9e37_79b9_7f4a_7c15);
        let maximize = seed % 2 == 1;
        let step = STEPS[(seed / 2 % 5) as usize];
        let presolve = seed % 3 != 0;
        // The enumeration minimizes: a maximum is the minimum of the negation.
        let sign = if maximize { -1 } else { 1 };
        let mut minimized = case.clone();
        for cost in &mut minimized.objective {
            *cost *= sign;
        }
        let expected = brute_force(&minimized)
            .map(|(objective, _)| step * (i64::from(sign) * objective) as f64 + 0.3 * 0.7);
        let (problem, vars) = build_lattice_problem(&case, step, maximize);
        let mut options = SolveOptions::default();
        options.presolve = presolve;
        let context = format!("seed {seed}, step {step}, maximize {maximize}, presolve {presolve}");
        match (expected, problem.solve_with(options)) {
            (None, Err(Error::Infeasible)) => {}
            (None, other) => panic!("{context}: expected infeasible, got {other:?}; {case:?}"),
            (Some(objective), Ok(outcome)) => {
                let solution = expect_solution(outcome);
                assert_eq!(
                    solution.status(),
                    SolutionStatus::Optimal,
                    "{context}: {case:?}"
                );
                let costs: f64 = case.objective[..case.n]
                    .iter()
                    .map(|&c| f64::from(c).abs() * step)
                    .sum();
                assert!(
                    (solution.objective() - objective).abs() < 1e-7 + int_tol() * costs,
                    "{context}: objective {}, expected {objective}; {case:?}",
                    solution.objective()
                );
                let mut values = [0; 4];
                for (v, value) in values.iter_mut().enumerate().take(case.n) {
                    let x = solution.var_value(vars[v]);
                    assert!(
                        (x - x.round()).abs() <= int_tol(),
                        "{context}: x{v} = {x} is not integral within int_tol; {case:?}"
                    );
                    *value = x.round() as i32;
                }
                assert!(
                    case.rows.iter().all(|row| row_holds(row, &values, case.n)),
                    "{context}: solver returned infeasible values {values:?}; {case:?}"
                );
            }
            (Some(expected), other) => {
                panic!("{context}: expected {expected}, got {other:?}; {case:?}")
            }
        }
    }
}

#[test]
fn mixed_integer_models_match_integer_enumeration_and_analytic_lp() {
    for seed in 0..25_000 {
        let case = generated_mixed_case(seed);
        let expected = mixed_oracle(&case);
        let (problem, vars) = build_mixed_problem(&case);
        match (expected, problem.solve()) {
            (None, Err(Error::Infeasible)) => {}
            (None, other) => panic!("seed {seed}: expected infeasible, got {other:?}; {case:?}"),
            (Some((objective, _, _)), Ok(outcome)) => {
                let solution = expect_solution(outcome);
                assert_eq!(
                    solution.status(),
                    SolutionStatus::Optimal,
                    "seed {seed}: {case:?}"
                );
                assert!(
                    (solution.objective() - objective).abs()
                        < 1e-6 + int_tol() * mixed_objective_reach(&case),
                    "seed {seed}: objective {}, expected {objective}; {case:?}",
                    solution.objective()
                );
                for &var in &vars[..case.n_int] {
                    let value = solution.var_value(var);
                    assert!(
                        (value - value.round()).abs() <= int_tol(),
                        "seed {seed}: {value} is not integral within int_tol; {case:?}"
                    );
                }
            }
            (Some(expected), other) => {
                panic!("seed {seed}: expected {expected:?}, got {other:?}; {case:?}")
            }
        }
    }
}

#[test]
fn integer_edits_match_fresh_exhaustive_models() {
    for seed in 0..10_000 {
        let case = generated_case(seed ^ 0x5bf0_3635);
        let Some((original_objective, _)) = brute_force(&case) else {
            continue;
        };
        let (problem, vars, _) = build_problem(&case, None);
        let solution = expect_solution(problem.solve().unwrap_or_else(|error| {
            panic!("seed {seed}: initial solve failed: {error}; {case:?}")
        }));

        let fixed_var = seed as usize % case.n;
        let fixed_value = if seed % 2 == 0 {
            case.lo[fixed_var]
        } else {
            case.hi[fixed_var]
        };
        let mut fixed_case = case.clone();
        fixed_case.lo[fixed_var] = fixed_value;
        fixed_case.hi[fixed_var] = fixed_value;
        let fixed_expected = brute_force(&fixed_case);
        match (
            fixed_expected,
            solution
                .clone()
                .fix_var(vars[fixed_var], f64::from(fixed_value)),
        ) {
            (None, Err(Error::Infeasible)) => {}
            (None, other) => panic!(
                "seed {seed}: fixed model should be infeasible, got {other:?}; {fixed_case:?}"
            ),
            (Some((objective, _)), Ok(fixed)) => {
                let fixed = expect_solution(fixed);
                assert_solution(&fixed_case, &vars, seed, objective, &fixed);
                let (unfixed, was_fixed) = fixed
                    .unfix_var(vars[fixed_var])
                    .unwrap_or_else(|error| panic!("seed {seed}: unfix failed: {error}"));
                assert!(was_fixed, "seed {seed}: fix was not recorded");
                let unfixed = expect_solution(unfixed);
                assert_solution(&case, &vars, seed, original_objective, &unfixed);
            }
            (Some(expected), other) => panic!(
                "seed {seed}: fixed model expected {expected:?}, got {other:?}; {fixed_case:?}"
            ),
        }

        let mut rng = Lcg(seed ^ 0x243f_6a88_85a3_08d3);
        let mut coeffs = [0; 4];
        for coeff in &mut coeffs[..case.n] {
            *coeff = rng.range(-5, 5);
        }
        if coeffs[..case.n].iter().all(|&coeff| coeff == 0) {
            coeffs[0] = 1;
        }
        let added_row = Row {
            coeffs,
            op: if seed % 2 == 0 {
                ComparisonOp::Le
            } else {
                ComparisonOp::Ge
            },
            rhs: rng.range(-10, 10),
            scale: if seed % 3 == 0 { 1e-6 } else { 1e6 },
        };
        let mut edited_case = case.clone();
        edited_case.rows.push(added_row);
        let edited_expected = brute_force(&edited_case);
        let edited = solution
            .add_constraint(
                (0..case.n).map(|v| (vars[v], f64::from(added_row.coeffs[v]) * added_row.scale)),
                added_row.op,
                f64::from(added_row.rhs) * added_row.scale,
            )
            .map(|(outcome, _)| outcome);
        match (edited_expected, edited) {
            (None, Err(Error::Infeasible)) => {}
            (None, other) => panic!(
                "seed {seed}: edited model should be infeasible, got {other:?}; {edited_case:?}"
            ),
            (Some((objective, _)), Ok(edited)) => {
                let edited = expect_solution(edited);
                assert_solution(&edited_case, &vars, seed, objective, &edited)
            }
            (Some(expected), other) => panic!(
                "seed {seed}: edited model expected {expected:?}, got {other:?}; {edited_case:?}"
            ),
        }
    }
}

#[test]
fn mixed_scale_active_rows_do_not_hide_a_feasible_integer_point() {
    // The second row can only be repaired by moving the first row's slack.
    // The unscaled tableau coefficient is 1.2e-12, below the simplex's absolute
    // pivot threshold; equilibration keeps the feasible model numerically
    // resolvable.
    let case = Case {
        n: 2,
        lo: [1, -2, 0, 0],
        hi: [2, 3, 0, 0],
        objective: [-2, 6, 0, 0],
        rows: vec![
            Row {
                coeffs: [4, 5, 0, 0],
                op: ComparisonOp::Ge,
                rhs: 13,
                scale: 1e6,
            },
            Row {
                coeffs: [7, 6, 0, 0],
                op: ComparisonOp::Ge,
                rhs: 26,
                scale: 1e-6,
            },
        ],
    };
    let (expected, values) = brute_force(&case).expect("fixture is feasible");
    assert_eq!((expected, values), (8, [2, 2, 0, 0]));

    let (problem, vars, _) = build_problem(&case, None);
    let solution = expect_solution(
        problem
            .solve()
            .expect("a feasible bounded ILP must not be classified as infeasible"),
    );
    assert_solution(&case, &vars, 5_155, expected, &solution);
}

#[test]
fn mixed_scale_pure_lp_is_not_misclassified_infeasible() {
    // The pure-LP twin of `mixed_scale_active_rows_...`: identical rows at 1e6
    // and 1e-6 scale, but continuous variables. The infeasible-when-feasible
    // misclassification lives in the simplex, so a pure LP is exposed to it too
    // unless its rows are equilibrated. The unique LP optimum is x=2, y=2 (the
    // second row binds y >= 2 and x pins at its upper bound), objective 8.
    let mut p = Problem::new(OptimizationDirection::Minimize);
    let x = p.add_var(-2.0, (1.0, 2.0));
    let y = p.add_var(6.0, (-2.0, 3.0));
    p.add_constraint([(x, 4.0e6), (y, 5.0e6)], ComparisonOp::Ge, 13.0e6);
    p.add_constraint([(x, 7.0e-6), (y, 6.0e-6)], ComparisonOp::Ge, 26.0e-6);

    let sol = expect_solution(
        p.solve()
            .expect("a feasible pure LP must not be classified as infeasible"),
    );
    assert_eq!(sol.status(), SolutionStatus::Optimal);
    assert!(
        (sol.objective() - 8.0).abs() < 1e-7,
        "objective {}",
        sol.objective()
    );
    assert!((sol.var_value(x) - 2.0).abs() < 1e-7);
    assert!((sol.var_value(y) - 2.0).abs() < 1e-7);
}

#[test]
fn mixed_scale_incremental_rows_are_not_misclassified_infeasible() {
    let mut problem = Problem::new(OptimizationDirection::Minimize);
    let x = problem.add_var(-2.0, (1.0, 2.0));
    let y = problem.add_var(6.0, (-2.0, 3.0));
    let solution = expect_solution(problem.solve().unwrap());
    let solution = expect_solution(
        solution
            .add_constraint([(x, 4.0e6), (y, 5.0e6)], ComparisonOp::Ge, 13.0e6)
            .map(|(outcome, _)| outcome)
            .unwrap(),
    );
    let solution = expect_solution(
        solution
            .add_constraint([(x, 7.0e-6), (y, 6.0e-6)], ComparisonOp::Ge, 26.0e-6)
            .map(|(outcome, _)| outcome)
            .unwrap(),
    );

    assert_eq!(solution.status(), SolutionStatus::Optimal);
    assert!((solution.objective() - 8.0).abs() < 1e-7);
    assert!((solution.var_value(x) - 2.0).abs() < 1e-7);
    assert!((solution.var_value(y) - 2.0).abs() < 1e-7);
}

#[test]
fn mixed_scale_branching_does_not_prune_the_true_optimum() {
    // The LP relaxation starts at (0.9, -2.25). After branching x <= 0, row
    // scaling and warm reoptimization must retain (0, -3) and its valid LP
    // bound so the true integer optimum remains in the search.
    let case = Case {
        n: 2,
        lo: [-3, -3, 0, 0],
        hi: [1, 3, 0, 0],
        objective: [-4, 2, 0, 0],
        rows: vec![
            Row {
                coeffs: [-5, 6, 0, 0],
                op: ComparisonOp::Ge,
                rhs: -18,
                scale: 1e-6,
            },
            Row {
                coeffs: [-5, -2, 0, 0],
                op: ComparisonOp::Ge,
                rhs: 0,
                scale: 1e6,
            },
            Row {
                coeffs: [0, 1, 0, 0],
                op: ComparisonOp::Ge,
                rhs: -9,
                scale: 1e-6,
            },
            Row {
                coeffs: [-4, 7, 0, 0],
                op: ComparisonOp::Le,
                rhs: -6,
                scale: 1.0,
            },
        ],
    };
    let (expected, values) = brute_force(&case).expect("fixture is feasible");
    assert_eq!((expected, values), (-6, [0, -3, 0, 0]));

    let (problem, vars, _) = build_problem(&case, None);
    let solution = expect_solution(problem.solve().expect("fixture is bounded and feasible"));
    assert_solution(&case, &vars, 2_505, expected, &solution);
}
