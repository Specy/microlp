//! Regression tests, each reproducing a bug and guarding against its return.

#[cfg(test)]
pub(crate) mod regression_tests {
    use crate::tests::oracle::{
        assert_solves_within_contract, assert_solves_within_contract_without_presolve,
        within_recommended_range, Model, Row, Var,
    };
    use crate::{ComparisonOp, OptimizationDirection, Problem};

    /// <https://github.com/Specy/microlp/issues/3>: a huge but *finite* variable
    /// bound (`f64::MAX`, `f32::MAX`, `i64::MAX`, …) must behave like
    /// `f64::INFINITY`. Such a bound used to be seeded into the simplex tableau
    /// as a literal value, which swamped the problem data (the rhs and
    /// coefficients lost all significance against it) and returned a wrong vertex
    /// — e.g. `[2, 0, 0]` (or a NaN objective) instead of `[2, 6.2, 1.6]`.
    #[test]
    fn issue_3_huge_upper_bound_behaves_like_infinity() {
        // Every one of these upper bounds must give the same answer as infinity.
        for upper in [f64::MAX, f32::MAX as f64, i64::MAX as f64, f64::INFINITY] {
            let mut problem = Problem::new(OptimizationDirection::Maximize);
            let x = problem.add_var(50.0, (2.0, f64::INFINITY));
            let y = problem.add_var(40.0, (0.0, 7.0));
            let z = problem.add_var(45.0, (0.0, upper));
            problem.add_constraint(&[(x, 3.0), (y, 2.0), (z, 1.0)], ComparisonOp::Le, 20.0);
            problem.add_constraint(&[(x, 2.0), (y, 1.0), (z, 3.0)], ComparisonOp::Le, 15.0);

            let sol = problem
                .solve()
                .unwrap()
                .into_solution()
                .expect("an unlimited bounded solve must return a solution");

            assert!(
                (sol.var_value(x) - 2.0).abs() < 1e-6,
                "x wrong for upper={upper:e}"
            );
            assert!(
                (sol.var_value(y) - 6.2).abs() < 1e-6,
                "y wrong for upper={upper:e}"
            );
            assert!(
                (sol.var_value(z) - 1.6).abs() < 1e-6,
                "z wrong for upper={upper:e}"
            );
            assert!(
                (sol.objective() - 420.0).abs() < 1e-6,
                "objective wrong for upper={upper:e}: got {}",
                sol.objective()
            );
        }
    }

    /// Issue #3 from the other side: a huge upper bound must not loosen the
    /// lower bound. Each bound's tolerance has the round-off floor of its own
    /// magnitude; one taken from the larger bound let `x ∈ [0, f64::MAX]` sit
    /// at `-5` and made an infeasible model Optimal.
    #[test]
    fn issue_3_huge_upper_bound_does_not_loosen_the_lower_bound() {
        for upper in [f64::MAX, f32::MAX as f64, 1e10, f64::INFINITY] {
            for presolve in [true, false] {
                let mut problem = Problem::new(OptimizationDirection::Minimize);
                let x = problem.add_var(1.0, (0.0, upper));
                let y = problem.add_var(1.0, (0.0, 10.0));
                problem.add_constraint([(x, 1.0), (y, 1.0)], ComparisonOp::Eq, -5.0);
                let got = problem.solve_with(crate::SolveOptions {
                    presolve,
                    ..crate::SolveOptions::default()
                });
                assert_eq!(
                    got.map(|_| "solved"),
                    Err(crate::Error::Infeasible),
                    "upper {upper:e}, presolve {presolve}"
                );
            }
        }
        // A lower bound of zero is held to the absolute tolerance, not to the
        // upper bound's round-off: min y with y ≥ 1 + 1e6 x pushes x down, and
        // x = -1e-6 (inside 1e-2, the round-off of 1e12) would give y = 0.
        for upper in [f64::MAX, 1e12, f64::INFINITY] {
            for presolve in [true, false] {
                let mut problem = Problem::new(OptimizationDirection::Minimize);
                let x = problem.add_var(0.0, (0.0, upper));
                let y = problem.add_var(1.0, (0.0, 10.0));
                problem.add_constraint([(y, 1.0), (x, -1e6)], ComparisonOp::Ge, 1.0);
                let sol = problem
                    .solve_with(crate::SolveOptions {
                        presolve,
                        ..crate::SolveOptions::default()
                    })
                    .unwrap()
                    .into_solution()
                    .unwrap();
                assert!(
                    sol[x] >= -1e-7 && (sol.objective() - 1.0).abs() < 1e-6,
                    "upper {upper:e}, presolve {presolve}: x = {:e}, objective {}",
                    sol[x],
                    sol.objective()
                );
            }
        }
    }

    /// Issue #3 in the ratio test: `max x` s.t. `-3x + y <= 1`,
    /// `0 <= x <= f64::MAX`, `0 <= y <= 1` is unbounded. A bound at or beyond
    /// 2^52 on its side of infinity is infinite for the whole solve; one kept
    /// only out of the starting vertex let the primal simplex move `x` onto
    /// it and overflow the row into an `InternalError`.
    #[test]
    fn huge_bound_on_an_improving_ray_is_unbounded() {
        for upper in [f64::MAX, 1e20, f64::INFINITY] {
            for presolve in [true, false] {
                let mut problem = Problem::new(OptimizationDirection::Maximize);
                let x = problem.add_var(1.0, (0.0, upper));
                let y = problem.add_var(0.0, (0.0, 1.0));
                problem.add_constraint([(x, -3.0), (y, 1.0)], ComparisonOp::Le, 1.0);
                let got = problem.solve_with(crate::SolveOptions {
                    presolve,
                    ..crate::SolveOptions::default()
                });
                assert_eq!(
                    got.map(|_| "solved"),
                    Err(crate::Error::Unbounded),
                    "upper {upper:e}, presolve {presolve}"
                );
            }
        }
    }

    /// The bound infinity is 2^52 (`INFINITE_BOUND`), pinned on both sides: a
    /// bound from 2^52 on is no bound at all, so `max x` with `x ≤ 5e15` is
    /// unbounded and a solution can lie beyond such a bound, while a bound
    /// below it binds. The next test gives the reason for the choice.
    #[test]
    fn a_bound_from_2_pow_52_is_infinite_and_one_below_binds() {
        let two_52 = 2.0f64.powi(52);
        for presolve in [true, false] {
            let options = || crate::SolveOptions {
                presolve,
                ..crate::SolveOptions::default()
            };
            for upper in [
                two_52,
                5e15,
                1e19,
                i64::MAX as f64,
                two_52 - 1.0,
                4e15,
                1e15,
            ] {
                let mut problem = Problem::new(OptimizationDirection::Maximize);
                let x = problem.add_var(1.0, (0.0, upper));
                let y = problem.add_var(0.0, (0.0, 1.0));
                problem.add_constraint([(x, -3.0), (y, 1.0)], ComparisonOp::Le, 1.0);
                let got = problem
                    .solve_with(options())
                    .map(|outcome| outcome.into_solution().unwrap()[x]);
                let want = if upper >= two_52 {
                    Err(crate::Error::Unbounded)
                } else {
                    Ok(upper)
                };
                assert_eq!(got, want, "upper {upper:e}, presolve {presolve}");
            }
            // The bound of 2^53 is infinite, so the row alone stops `x`.
            let mut problem = Problem::new(OptimizationDirection::Maximize);
            let x = problem.add_var(1.0, (0.0, 2.0 * two_52));
            problem.add_constraint([(x, 1.0)], ComparisonOp::Le, 1e16);
            let solution = problem
                .solve_with(options())
                .unwrap()
                .into_solution()
                .unwrap();
            assert_eq!(solution[x], 1e16, "presolve {presolve}");
        }
    }

    /// Why the bound infinity is 2^52 and not larger, such as 1e20: a bound
    /// above it that stands for infinity, as `i64::MAX` does in issue #3,
    /// must not change the answer, and it would once a var sat at it, since a
    /// row beside such a value is held to the round-off of its magnitude,
    /// units at 2^52. `min x0 + x1 + 2 x2` s.t. `x0 + 2 x1 + 2 x2 >= 9`,
    /// `x1 ∈ [4, 10]` keeps its optimum -1 with `x0` and `x2` written as
    /// `[-H, H]`, and issue #3's model with `z ≤ H` keeps its 420.
    #[test]
    fn a_bound_from_2_pow_52_standing_for_infinity_keeps_the_answer() {
        for h in [5e15, 1e16, 1e17, 1e19, i64::MAX as f64] {
            for presolve in [true, false] {
                let options = crate::SolveOptions {
                    presolve,
                    ..crate::SolveOptions::default()
                };
                let mut problem = Problem::new(OptimizationDirection::Minimize);
                let x0 = problem.add_var(1.0, (-h, h));
                let x1 = problem.add_var(1.0, (4.0, 10.0));
                let x2 = problem.add_var(2.0, (-h, h));
                problem.add_constraint([(x0, 1.0), (x1, 2.0), (x2, 2.0)], ComparisonOp::Ge, 9.0);
                let objective = problem
                    .solve_with(options.clone())
                    .unwrap_or_else(|e| panic!("H {h:e}, presolve {presolve}: {e:?}"))
                    .into_solution()
                    .unwrap()
                    .objective();
                assert!(
                    (objective + 1.0).abs() < 1e-9,
                    "H {h:e}, presolve {presolve}: objective {objective}"
                );

                let mut problem = Problem::new(OptimizationDirection::Maximize);
                let x = problem.add_var(50.0, (2.0, f64::INFINITY));
                let y = problem.add_var(40.0, (0.0, 7.0));
                let z = problem.add_var(45.0, (0.0, h));
                problem.add_constraint([(x, 3.0), (y, 2.0), (z, 1.0)], ComparisonOp::Le, 20.0);
                problem.add_constraint([(x, 2.0), (y, 1.0), (z, 3.0)], ComparisonOp::Le, 15.0);
                let objective = problem
                    .solve_with(options)
                    .unwrap_or_else(|e| panic!("issue 3, z <= {h:e}, presolve {presolve}: {e:?}"))
                    .into_solution()
                    .unwrap()
                    .objective();
                assert!(
                    (objective - 420.0).abs() < 1e-6,
                    "issue 3, z <= {h:e}, presolve {presolve}: objective {objective}"
                );
            }
        }
    }

    /// A var whose whole range lies beyond 2^52 (a lower bound of 5e15, or
    /// 2^52 itself) still takes its far bound (`f64::MAX`, `i64::MAX`, 1e20)
    /// as infinite: each side of a range is judged on its own, so the model
    /// solves to the bit as if written with `f64::INFINITY`, and with the
    /// bounds mirrored (`x ∈ [-f64::MAX, -5e15]`) it is infeasible. Kept as
    /// written, the far bound became the starting point of `x`, overflowing
    /// the rows or giving an answer 14 short.
    #[test]
    fn a_var_beyond_2_pow_52_takes_its_far_bound_as_infinite() {
        let two_52 = 2.0f64.powi(52);
        let solve = |direction, (lo, hi): (f64, f64), milp: bool, presolve: bool| {
            let mut problem = Problem::new(direction);
            let x = problem.add_var(1.0, (lo, hi));
            let y = problem.add_var(1.0, (0.0, 10.0));
            let z = problem.add_var(-2.0, (f64::NEG_INFINITY, f64::INFINITY));
            if milp {
                let n = problem.add_integer_var(0.0, (0.0, 1.0));
                problem.add_constraint([(n, 1.0)], ComparisonOp::Le, 1.0);
            }
            problem.add_constraint([(x, 1.0), (y, 2.0), (z, -1.0)], ComparisonOp::Le, 7.0);
            problem.add_constraint([(x, -3.0), (y, 1.0), (z, 1.0)], ComparisonOp::Le, 1.0);
            problem
                .solve_with(crate::SolveOptions {
                    presolve,
                    ..crate::SolveOptions::default()
                })
                .map(|outcome| {
                    let solution = outcome.into_solution().unwrap();
                    (solution.objective(), solution[x], solution[y], solution[z])
                })
        };
        for milp in [false, true] {
            for presolve in [true, false] {
                let case = |near: f64| format!("x >= {near:e}, milp {milp}, presolve {presolve}");
                for near in [5e15, two_52] {
                    let want = solve(
                        OptimizationDirection::Maximize,
                        (near, f64::INFINITY),
                        milp,
                        presolve,
                    )
                    .unwrap_or_else(|e| panic!("{}: {e:?}", case(near)));
                    let (objective, x, y, z) = want;
                    assert!(
                        x == near
                            && y == 0.0
                            && (z - (near - 7.0)).abs() <= 1e-12 * near
                            && (objective - (14.0 - near)).abs() <= 1e-12 * near,
                        "{}: {want:?}",
                        case(near)
                    );
                    for far in [f64::MAX, i64::MAX as f64, 1e20, f64::INFINITY] {
                        let got =
                            solve(OptimizationDirection::Maximize, (near, far), milp, presolve);
                        assert_eq!(got, Ok(want), "{}, x <= {far:e}", case(near));
                        let got = solve(
                            OptimizationDirection::Minimize,
                            (-far, -near),
                            milp,
                            presolve,
                        );
                        assert_eq!(
                            got,
                            Err(crate::Error::Infeasible),
                            "mirror of {}, x >= {:e}",
                            case(near),
                            -far
                        );
                    }
                }
            }
        }
    }

    /// The limit of the per-side rule of the last test: only a bound that
    /// leaves the var room toward it stands for infinity. A var fixed beyond
    /// 2^52 stays fixed (as `fix_var` fixes one at a value the solve reported
    /// there), and an empty range beyond it stays infeasible. Any other bound
    /// from 2^52 on its side of infinity is infinite, also beside a bound out
    /// there: `max x` with `x ∈ [5e15, 1e16]` is `Unbounded`. Each case also
    /// runs mirrored (`x → -x`), where the lower bound could be taken for
    /// infinity.
    #[test]
    fn a_var_fixed_or_empty_beyond_2_pow_52_keeps_its_bounds() {
        use crate::Error::{Infeasible, Unbounded};
        use OptimizationDirection::{Maximize, Minimize};
        let two_52 = 2.0f64.powi(52);
        for milp in [false, true] {
            for presolve in [true, false] {
                // `x + y` s.t. `x + y >= 1`, `y ∈ [0, 10]`, `x ∈ [lo, hi]`;
                // with `mirror`, the same model in `x' = -x`, its answer mapped
                // back to `x`.
                let solve = |direction, (lo, hi): (f64, f64), mirror: bool| {
                    let (sign, lo, hi) = if mirror {
                        (-1.0, -hi, -lo)
                    } else {
                        (1.0, lo, hi)
                    };
                    let mut problem = Problem::new(direction);
                    let x = problem.add_var(sign, (lo, hi));
                    let y = problem.add_var(1.0, (0.0, 10.0));
                    if milp {
                        let n = problem.add_integer_var(0.0, (0.0, 1.0));
                        problem.add_constraint([(n, 1.0)], ComparisonOp::Le, 1.0);
                    }
                    problem.add_constraint([(x, sign), (y, 1.0)], ComparisonOp::Ge, 1.0);
                    problem
                        .solve_with(crate::SolveOptions {
                            presolve,
                            ..crate::SolveOptions::default()
                        })
                        .map(|outcome| sign * outcome.into_solution().unwrap()[x])
                };
                for mirror in [false, true] {
                    let case = format!("milp {milp}, presolve {presolve}, mirror {mirror}");
                    for value in [two_52, 5e15, 1e20] {
                        for direction in [Maximize, Minimize] {
                            assert_eq!(
                                solve(direction, (value, value), mirror),
                                Ok(value),
                                "{case}: {direction:?}, x fixed at {value:e}"
                            );
                        }
                    }
                    for (lo, hi) in [(6e15, 5e15), (f64::MAX, two_52)] {
                        assert_eq!(
                            solve(Maximize, (lo, hi), mirror),
                            Err(Infeasible),
                            "{case}: x in [{lo:e}, {hi:e}]"
                        );
                    }
                    assert_eq!(
                        solve(Maximize, (5e15, 1e16), mirror),
                        Err(Unbounded),
                        "{case}: max, x in [5e15, 1e16]"
                    );
                    assert_eq!(
                        solve(Minimize, (5e15, 1e16), mirror),
                        Ok(5e15),
                        "{case}: min, x in [5e15, 1e16]"
                    );
                }
            }
        }
    }

    /// Issue #3 through a basis reload: bounds of `±f64::MAX` are infinite
    /// for the whole solve, so reloading a basis in which the free `x` and
    /// `z` are non-basic (the root basis, after the warm-start hint is
    /// evaluated) puts them at zero, not at `-f64::MAX`, where `x + z`
    /// overflows to `-inf` in `x + z <= 5`.
    #[test]
    fn huge_bounds_stay_infinite_across_a_basis_reload() {
        for presolve in [true, false] {
            let mut problem = Problem::new(OptimizationDirection::Minimize);
            let n = problem.add_integer_var(1.0, (0.0, 10.0));
            let x = problem.add_var(0.0, (-f64::MAX, f64::MAX));
            let z = problem.add_var(0.0, (-f64::MAX, f64::MAX));
            problem.add_constraint([(n, 1.0)], ComparisonOp::Ge, 1.5);
            problem.add_constraint([(x, 1.0), (z, 1.0)], ComparisonOp::Le, 5.0);
            let options = crate::SolveOptions {
                presolve,
                warm_start: Some(vec![(n, 2.0)]),
                ..crate::SolveOptions::default()
            };
            let sol = problem
                .solve_with(options)
                .unwrap_or_else(|e| panic!("presolve {presolve}: {e:?}"))
                .into_solution()
                .unwrap();
            assert_eq!(sol.objective(), 2.0, "presolve {presolve}");
            assert!(
                sol[x].abs() < 1e10 && sol[z].abs() < 1e10 && sol[x] + sol[z] <= 5.0 + 1e-7,
                "presolve {presolve}: x = {:e}, z = {:e}",
                sol[x],
                sol[z]
            );
        }
    }

    /// `fix_var` accepts a value the solve reported (issue #47's contract)
    /// beyond a bound from 2^52 on, which the solve takes as infinite:
    /// `x ≤ 5e15` is no bound, the row stops `x` at 1e16, and fixing `x`
    /// there restates the answer, on the LP and the MIP path. The bound is
    /// made infinite where the var is added, so no check sees it as written.
    #[test]
    fn fix_var_accepts_a_reported_value_beyond_a_bound_from_2_pow_52() {
        for milp in [false, true] {
            for presolve in [true, false] {
                let mut problem = Problem::new(OptimizationDirection::Maximize);
                let x = problem.add_var(1.0, (0.0, 5e15));
                if milp {
                    let n = problem.add_integer_var(0.0, (0.0, 1.0));
                    problem.add_constraint([(n, 1.0)], ComparisonOp::Le, 1.0);
                }
                problem.add_constraint([(x, 1.0)], ComparisonOp::Le, 1e16);
                let solution = problem
                    .solve_with(crate::SolveOptions {
                        presolve,
                        ..crate::SolveOptions::default()
                    })
                    .unwrap()
                    .into_solution()
                    .unwrap();
                let value = solution[x];
                assert_eq!(value, 1e16, "milp {milp}, presolve {presolve}");
                let refixed = solution
                    .fix_var(x, value)
                    .unwrap_or_else(|e| {
                        panic!("milp {milp}, presolve {presolve}: fix_var(x, {value:e}) gave {e:?}")
                    })
                    .into_solution()
                    .unwrap();
                assert_eq!(refixed[x], 1e16, "milp {milp}, presolve {presolve}");
            }
        }
    }

    /// <https://github.com/Specy/microlp/issues/42>: an always-feasible integer
    /// model must solve no matter how large `x`'s upper bound is. The only
    /// feasible point of `3x + 2y = 5` with `x` integer and `y ∈ [0, 1]` is
    /// `x = 1, y = 1` (objective 1). In 0.4.0, upper bounds of the form `2^k + 2`
    /// made `solve()` return `Err` for even `k` (a bound-magnitude rounding
    /// interaction), even though the feasible point never changes.
    #[test]
    fn issue_42_large_integer_bound_stays_feasible() {
        // The reported bounds are 2^k + 2 for k = 20..=30 (which alternately
        // failed); sweep those and their immediate neighbours as a guard.
        for k in 20..=30u32 {
            for max in [(1i64 << k), (1i64 << k) + 1, (1i64 << k) + 2] {
                let max = max as i32;
                let mut problem = Problem::new(OptimizationDirection::Maximize);
                let x = problem.add_integer_var(1.0, (0.0, max as f64));
                let y = problem.add_var(0.0, (0.0, 1.0));
                problem.add_constraint([(x, 3.0), (y, 2.0)], ComparisonOp::Eq, 5.0);

                let sol = problem
                    .solve()
                    .unwrap_or_else(|e| panic!("max={max} (~2^{k}) must be feasible, got {e:?}"))
                    .into_solution()
                    .unwrap_or_else(|interrupted| {
                        panic!("max={max} (~2^{k}) must finish without limits, got {interrupted:?}")
                    });

                assert!(
                    (sol.var_value(x) - 1.0).abs() < 1e-6,
                    "x wrong for max={max}"
                );
                assert!(
                    (sol.var_value(y) - 1.0).abs() < 1e-6,
                    "y wrong for max={max}"
                );
                assert!(
                    (sol.objective() - 1.0).abs() < 1e-6,
                    "objective wrong for max={max}: got {}",
                    sol.objective()
                );
            }
        }
    }

    /// A variant of issue #44's model: maximise `-x1` s.t.
    /// `8.510167104926385 x2 == 0` (when `first_eq`) and `-x1 + tiny x2 == 0`,
    /// `x1 ∈ [-1, 0]`, `x2 ∈ [0, 1]`, and, when `integer_var`, an integer var
    /// fixed at zero by its bounds and in no row or objective.
    struct Issue44 {
        tiny: f64,
        integer_var: bool,
        first_eq: bool,
    }

    /// Solves an issue-44 variant and returns `(objective, x1, x2)`.
    fn solve_issue_44(variant: Issue44) -> (f64, f64, f64) {
        let Issue44 {
            tiny,
            integer_var,
            first_eq,
        } = variant;
        let mut problem = Problem::new(OptimizationDirection::Maximize);
        let x1 = problem.add_var(-1.0, (-1.0, 0.0));
        let x2 = problem.add_var(0.0, (0.0, 1.0));
        if integer_var {
            problem.add_integer_var(0.0, (0.0, 0.0));
        }
        if first_eq {
            problem.add_constraint([(x2, 8.510167104926385)], ComparisonOp::Eq, 0.0);
        }
        problem.add_constraint([(x1, -1.0), (x2, tiny)], ComparisonOp::Eq, 0.0);
        let sol = problem
            .solve()
            .unwrap_or_else(|e| panic!("tiny={tiny:e}: must solve, got {e:?}"))
            .into_solution()
            .unwrap_or_else(|i| panic!("tiny={tiny:e}: must finish without limits, got {i:?}"));
        (sol.objective(), sol.var_value(x1), sol.var_value(x2))
    }

    /// <https://github.com/Specy/microlp/issues/44>: a feasible, bounded MILP
    /// failed with `InternalError`. Its only feasible point is `x1 = x2 = 0`,
    /// so the answer is `Ok` with objective `0`.
    #[test]
    fn issue_44_feasible_bounded_milp_solves() {
        let tiny = -1.190834764418229e-8;

        // The reported model and its neighbouring coefficients; in each the
        // only feasible point is x1 = x2 = 0.
        for t in [tiny, -1e-7, -1e-8, -1e-9, -1e-12] {
            let (obj, x1, x2) = solve_issue_44(Issue44 {
                tiny: t,
                integer_var: true,
                first_eq: true,
            });
            assert!(
                obj.abs() < 1e-9 && x1.abs() < 1e-9 && x2.abs() < 1e-9,
                "tiny={t:e}: got obj={obj:e} x1={x1:e} x2={x2:e}, expected all zero"
            );
        }

        // The same LP down the pure-LP path, with no integer variable.
        let (obj, x1, x2) = solve_issue_44(Issue44 {
            tiny,
            integer_var: false,
            first_eq: true,
        });
        assert!(
            obj.abs() < 1e-9 && x1.abs() < 1e-9 && x2.abs() < 1e-9,
            "pure LP: got obj={obj:e} x1={x1:e} x2={x2:e}, expected all zero"
        );

        // Without the first row, x2 reaches its upper bound and the optimum is
        // -tiny at x1 = tiny, x2 = 1: a fix that dropped small coefficients
        // from the ratio tests would answer 0 here.
        let (obj, x1, x2) = solve_issue_44(Issue44 {
            tiny,
            integer_var: true,
            first_eq: false,
        });
        assert!(
            (obj + tiny).abs() < 1e-14 && (x1 - tiny).abs() < 1e-14 && (x2 - 1.0).abs() < 1e-9,
            "no first row: got obj={obj:e} x1={x1:e} x2={x2:e}, expected obj={:e} x1={tiny:e} x2=1",
            -tiny
        );
    }

    /// <https://github.com/Specy/microlp/issues/47>: `Solution::fix_var` must
    /// accept the value the solve just reported for a var in an equality row
    /// (it returned `Infeasible`), since the fix only restates what the row
    /// forces. The `Le` row is a control, and the third case moves the value
    /// off the var's bounds and away from zero. Releasing the fix returns to
    /// that value.
    #[test]
    fn issue_47_fix_var_accepts_the_value_solve_returned() {
        for (op, rhs, hi) in [
            (ComparisonOp::Eq, 0.0, 1.0),
            (ComparisonOp::Le, 0.0, 1.0),
            (ComparisonOp::Eq, 1.0, 2.0),
        ] {
            let mut problem = Problem::new(OptimizationDirection::Minimize);
            let x = problem.add_var(-1.0, (0.0, hi));
            problem.add_constraint([(x, 1.0)], op, rhs);

            let solution = problem
                .solve()
                .unwrap_or_else(|e| panic!("x in [0, {hi}], x {op:?} {rhs}: must solve, got {e:?}"))
                .into_solution()
                .unwrap_or_else(|i| {
                    panic!("x in [0, {hi}], x {op:?} {rhs}: must finish without limits, got {i:?}")
                });

            // Minimising -x drives x up to the row, so the reported value is
            // the rhs in all three models.
            let value = solution.var_value(x);
            assert!(
                (value - rhs).abs() < 1e-9,
                "x in [0, {hi}], x {op:?} {rhs}: solve gave x = {value:?}, expected {rhs:?}"
            );

            let refixed = solution
                .fix_var(x, value)
                .unwrap_or_else(|e| {
                    panic!("x in [0, {hi}], x {op:?} {rhs}: fix_var(x, {value:?}) gave {e:?}")
                })
                .into_solution()
                .unwrap_or_else(|i| {
                    panic!("x in [0, {hi}], x {op:?} {rhs}: fix_var must finish, got {i:?}")
                });

            let fixed_value = refixed.var_value(x);
            assert!(
                (fixed_value - value).abs() < 1e-9,
                "x in [0, {hi}], x {op:?} {rhs}: after fix_var(x, {value:?}) x = {fixed_value:?}"
            );

            let (restored, was_fixed) = refixed.unfix_var(x).unwrap_or_else(|e| {
                panic!("x in [0, {hi}], x {op:?} {rhs}: unfix_var(x) gave {e:?}")
            });
            assert!(
                was_fixed,
                "x in [0, {hi}], x {op:?} {rhs}: unfix_var(x) found no fix"
            );
            let restored = restored.into_solution().unwrap_or_else(|i| {
                panic!("x in [0, {hi}], x {op:?} {rhs}: unfix_var must finish, got {i:?}")
            });
            let restored_value = restored.var_value(x);
            assert!(
                (restored_value - value).abs() < 1e-9,
                "x in [0, {hi}], x {op:?} {rhs}: after unfix_var(x) x = {restored_value:?}"
            );
        }
    }

    /// The other side of issue #47: a fix the equality row cannot meet is
    /// `Infeasible`. `x = 1` over `x ∈ [0, 2]` solves with `x` basic, and a
    /// fix at `0.5`, within the bounds, leaves the row unmet.
    #[test]
    fn issue_47_fix_var_off_the_equality_value_is_infeasible() {
        let mut problem = Problem::new(OptimizationDirection::Minimize);
        let x = problem.add_var(-1.0, (0.0, 2.0));
        problem.add_constraint([(x, 1.0)], ComparisonOp::Eq, 1.0);
        let solution = problem.solve().unwrap().into_solution().unwrap();
        let value = solution[x];
        assert!((value - 1.0).abs() < 1e-9, "fixture: x = {value:?}");
        let fixed = solution.fix_var(x, 0.5);
        assert!(
            matches!(fixed, Err(crate::Error::Infeasible)),
            "fix_var(x, 0.5) gave {fixed:?}"
        );
    }

    /// `fix_var` applies a fix as bounds (issue #47), so a var fixed again is
    /// validated against the bounds it had before the first fix, not the
    /// pinned ones: on `[0, 3]`, fixed at `0.5`, it can be fixed at `2` but
    /// not at `3.5`. Releasing it then restores those bounds and the optimum
    /// in one step, and a second release finds no fix.
    #[test]
    fn issue_47_refix_validates_against_original_bounds_and_unfix_restores() {
        let mut problem = Problem::new(OptimizationDirection::Maximize);
        let x = problem.add_var(1.0, (0.0, 3.0));
        let y = problem.add_var(2.0, (0.0, 3.0));
        problem.add_constraint([(x, 1.0), (y, 1.0)], ComparisonOp::Le, 4.0);
        let solution = problem.solve().unwrap().into_solution().unwrap();
        let optimum = (solution[x], solution[y], solution.objective());

        let fixed = solution.fix_var(x, 0.5).unwrap().into_solution().unwrap();
        let refixed = fixed
            .fix_var(x, 2.0)
            .unwrap_or_else(|e| panic!("fix_var(x, 2) on x fixed at 0.5 gave {e:?}"))
            .into_solution()
            .unwrap();
        assert!(
            (refixed[x] - 2.0).abs() < 1e-9 && (refixed[y] - 2.0).abs() < 1e-9,
            "after fix_var(x, 2): x = {:?}, y = {:?}",
            refixed[x],
            refixed[y]
        );
        let beyond = refixed.clone().fix_var(x, 3.5);
        assert!(
            matches!(beyond, Err(crate::Error::Infeasible)),
            "fix_var(x, 3.5) on x fixed at 2 gave {beyond:?}"
        );

        let (restored, was_fixed) = refixed.unfix_var(x).unwrap();
        assert!(was_fixed);
        let restored = restored.into_solution().unwrap();
        let answer = (restored[x], restored[y], restored.objective());
        assert!(
            (answer.0 - optimum.0).abs() < 1e-9
                && (answer.1 - optimum.1).abs() < 1e-9
                && (answer.2 - optimum.2).abs() < 1e-9,
            "after unfix_var(x): {answer:?}, expected the optimum {optimum:?}"
        );
        let (_, was_fixed) = restored.unfix_var(x).unwrap();
        assert!(!was_fixed, "a second unfix_var(x) found a fix");
    }

    /// Issue #47 in general: a reported value may sit outside the var's
    /// bounds by round-off (here `0.2999999999999998` on `[0.3, 5.3]`), and a
    /// fix may lie within tolerance of the value a row forces (`2 x = 6`). A
    /// value within the bound tolerance fixes the var at that value, on the
    /// LP and the MIP path; one beyond it is `Infeasible`.
    #[test]
    fn issue_47_fix_var_accepts_a_value_within_the_bound_tolerance() {
        for milp in [false, true] {
            let mut problem = Problem::new(OptimizationDirection::Maximize);
            let x0 = problem.add_var(0.2, (0.3, 5.3));
            let x1 = problem.add_var(1.3, (-2.0, 0.0));
            if milp {
                problem.add_integer_var(0.0, (0.0, 1.0));
            }
            problem.add_constraint([(x0, 0.7), (x1, 0.3)], ComparisonOp::Le, 0.21);
            let solution = problem.solve().unwrap().into_solution().unwrap();
            let value = solution.var_value(x0);
            let refixed = solution
                .clone()
                .fix_var(x0, value)
                .unwrap_or_else(|e| panic!("milp {milp}: fix_var(x0, {value:?}) gave {e:?}"))
                .into_solution()
                .unwrap();
            assert!((refixed.var_value(x0) - 0.3).abs() < 1e-7, "milp {milp}");
            assert!(
                matches!(solution.fix_var(x0, 0.29), Err(crate::Error::Infeasible)),
                "milp {milp}: a value 0.01 below the bound must be refused"
            );
        }
        for presolve in [true, false] {
            let mut problem = Problem::new(OptimizationDirection::Minimize);
            let x = problem.add_var(1.0, (0.0, 10.0));
            let y = problem.add_var(1.0, (0.0, 10.0));
            problem.add_constraint([(x, 2.0)], ComparisonOp::Eq, 6.0);
            problem.add_constraint([(x, 1.0), (y, 1.0)], ComparisonOp::Ge, 4.0);
            let solution = problem
                .solve_with(crate::SolveOptions {
                    presolve,
                    ..crate::SolveOptions::default()
                })
                .unwrap()
                .into_solution()
                .unwrap();
            let refixed = solution
                .fix_var(x, 3.000000001)
                .unwrap_or_else(|e| {
                    panic!("presolve {presolve}: fix_var(x, 3.000000001) gave {e:?}")
                })
                .into_solution()
                .unwrap();
            assert!(
                (refixed.objective() - 4.0).abs() < 1e-6,
                "presolve {presolve}"
            );
        }
    }

    /// Issue #47 past a bound: `3 x = 3 + 1.5e-7` with `x ≤ 1` solves at
    /// `x = 1 + 5e-8`, within `x`'s bound tolerance, and `fix_var` at that
    /// value fixed `x` at the bound instead, where the row misses by
    /// `1.5e-7`. A fixed var gets no room in the proof, so the MILP path,
    /// whose edit re-solves from the root, answered `Infeasible`; a larger
    /// coefficient makes the miss larger.
    #[test]
    fn issue_47_fix_var_keeps_a_reported_value_past_a_bound() {
        for (coeff, rhs) in [(3.0, 3.0 + 1.5e-7), (1e6, 1e6 + 0.05)] {
            for milp in [false, true] {
                for presolve in [true, false] {
                    let case = format!("{coeff} x = {rhs}, milp {milp}, presolve {presolve}");
                    let mut problem = Problem::new(OptimizationDirection::Minimize);
                    let x = problem.add_var(-1.0, (0.0, 1.0));
                    if milp {
                        let z = problem.add_integer_var(1.0, (0.0, 3.0));
                        problem.add_constraint([(z, 1.0)], ComparisonOp::Ge, 1.0);
                    }
                    problem.add_constraint([(x, coeff)], ComparisonOp::Eq, rhs);
                    let solution = problem
                        .solve_with(crate::SolveOptions {
                            presolve,
                            ..crate::SolveOptions::default()
                        })
                        .unwrap_or_else(|e| panic!("{case}: solve gave {e:?}"))
                        .into_solution()
                        .unwrap();
                    let value = solution[x];
                    assert!(
                        value > 1.0,
                        "{case}: fixture: x = {value:?} lies past its bound"
                    );
                    let refixed = solution
                        .fix_var(x, value)
                        .unwrap_or_else(|e| panic!("{case}: fix_var(x, {value:?}) gave {e:?}"))
                        .into_solution()
                        .unwrap();
                    assert!(
                        (refixed[x] - value).abs() < 1e-9,
                        "{case}: after fix_var(x, {value:?}) x = {:?}",
                        refixed[x]
                    );
                }
            }
        }
    }

    /// The LP path of the test above, with the var to fix non-basic on a
    /// bound the solve widened: minimizing `x + 0.5 y` subject to
    /// `x + y >= 2 + 2.5e-7` over `[0, 1]^2` answers `y = 1 + 1e-7`, on its
    /// widened upper bound. Clamping the fixed value to the bound moved `y`
    /// back to `1`, where the row misses by more than the proof grants, so
    /// `fix_var(y, y)` answered `Infeasible`.
    #[test]
    fn fix_var_keeps_a_value_reported_on_a_widened_bound() {
        for presolve in [true, false] {
            let mut problem = Problem::new(OptimizationDirection::Minimize);
            let x = problem.add_var(1.0, (0.0, 1.0));
            let y = problem.add_var(0.5, (0.0, 1.0));
            problem.add_constraint([(x, 1.0), (y, 1.0)], ComparisonOp::Ge, 2.0 + 2.5e-7);
            let solution = problem
                .solve_with(crate::SolveOptions {
                    presolve,
                    ..crate::SolveOptions::default()
                })
                .unwrap_or_else(|e| panic!("presolve {presolve}: solve gave {e:?}"))
                .into_solution()
                .unwrap();
            let value = solution[y];
            assert!(
                value > 1.0,
                "presolve {presolve}: fixture: y = {value:?} lies past its bound"
            );
            let refixed = solution
                .fix_var(y, value)
                .unwrap_or_else(|e| panic!("presolve {presolve}: fix_var(y, {value:?}) gave {e:?}"))
                .into_solution()
                .unwrap();
            assert!(
                (refixed[y] - value).abs() < 1e-9,
                "presolve {presolve}: after fix_var(y, {value:?}) y = {:?}",
                refixed[y]
            );
        }
    }

    /// Fixing an integer var at a value within the integrality tolerance of
    /// an integer fixes it at that integer: kept at `2.0000005`, the var is
    /// not integral, yet branching skips a var whose range is under half a
    /// unit. Any other value is `Infeasible`, as `fix_var` documents.
    #[test]
    fn fix_var_on_an_integer_var_respects_its_domain() {
        for presolve in [true, false] {
            let mut problem = Problem::new(OptimizationDirection::Maximize);
            let x = problem.add_integer_var(1.0, (0.0, 10.0));
            let y = problem.add_var(1.0, (0.0, 1.0));
            problem.add_constraint([(x, 1.0), (y, 1.0)], ComparisonOp::Le, 5.5);
            let options = crate::SolveOptions {
                presolve,
                ..crate::SolveOptions::default()
            };
            let solution = problem
                .solve_with(options)
                .unwrap()
                .into_solution()
                .unwrap();
            let fixed = solution
                .clone()
                .fix_var(x, 2.0000005)
                .unwrap_or_else(|e| panic!("presolve {presolve}: fix_var(x, 2.0000005) gave {e:?}"))
                .into_solution()
                .unwrap();
            assert_eq!(fixed.var_value(x), 2.0, "presolve {presolve}");
            assert!(
                matches!(solution.fix_var(x, 2.4), Err(crate::Error::Infeasible)),
                "presolve {presolve}: 2.4 is not an integer"
            );
        }
    }

    /// `fix_var` decides integrality with `int_tol`, the tolerance a
    /// solution's integer values meet: with `int_tol` raised to `1e-4`, a
    /// value `5e-5` off an integer is fixed at that integer, and at the
    /// default `1e-6` the same value is `Infeasible`.
    #[test]
    fn fix_var_decides_integrality_with_int_tol() {
        for (int_tol, accepted) in [(1e-4, true), (1e-6, false)] {
            let mut problem = Problem::new(OptimizationDirection::Maximize);
            let x = problem.add_integer_var(1.0, (0.0, 10.0));
            let y = problem.add_var(1.0, (0.0, 1.0));
            problem.add_constraint([(x, 1.0), (y, 1.0)], ComparisonOp::Le, 5.5);
            let options = crate::SolveOptions {
                int_tol,
                ..crate::SolveOptions::default()
            };
            let solution = problem
                .solve_with(options)
                .unwrap()
                .into_solution()
                .unwrap();
            let fixed = solution.fix_var(x, 2.00005);
            if accepted {
                let fixed = fixed.unwrap().into_solution().unwrap();
                assert_eq!(fixed.var_value(x), 2.0, "int_tol {int_tol}");
            } else {
                assert!(
                    matches!(fixed, Err(crate::Error::Infeasible)),
                    "int_tol {int_tol}: {fixed:?}"
                );
            }
        }
    }

    /// The switchable DC network of issue #48: per line
    /// `(from, to, susceptance, rating)`, a flow within its rating and a
    /// binary `on` whose big-M rows tie the flow to the bus angles (free but
    /// for the reference bus 0) while the line is on; per bus, generation
    /// (within `gen_max`, at `gen_cost`) less `demand` equals the flow out
    /// less the flow in; at most `max_off` lines off.
    pub(crate) fn switchable_dc_network(
        lines: &[(usize, usize, f64, f64)],
        demand: &[f64],
        gen_max: &[f64],
        gen_cost: &[f64],
        max_off: usize,
    ) -> Problem {
        let n = demand.len();
        let angle_max = 0.52;
        let big = angle_max * n as f64;
        let mut problem = Problem::new(OptimizationDirection::Minimize);

        // Bus angles: free, except the reference bus.
        let theta: Vec<_> = (0..n)
            .map(|i| match i {
                0 => problem.add_var(0.0, (0.0, 0.0)),
                _ => problem.add_var(0.0, (f64::NEG_INFINITY, f64::INFINITY)),
            })
            .collect();
        let gen: Vec<_> = (0..n)
            .map(|i| problem.add_var(gen_cost[i], (0.0, gen_max[i])))
            .collect();
        let flow: Vec<_> = lines
            .iter()
            .map(|&(_, _, _, r)| problem.add_var(0.0, (-r, r)))
            .collect();
        let on: Vec<_> = lines.iter().map(|_| problem.add_binary_var(0.0)).collect();

        for (e, &(i, j, b, r)) in lines.iter().enumerate() {
            let m = b * big;
            // |flow - b (theta_i - theta_j)| <= m (1 - on)
            problem.add_constraint(
                [(flow[e], 1.0), (theta[i], -b), (theta[j], b), (on[e], m)],
                ComparisonOp::Le,
                m,
            );
            problem.add_constraint(
                [(flow[e], 1.0), (theta[i], -b), (theta[j], b), (on[e], -m)],
                ComparisonOp::Ge,
                -m,
            );
            // |flow| <= r on
            problem.add_constraint([(flow[e], 1.0), (on[e], -r)], ComparisonOp::Le, 0.0);
            problem.add_constraint([(flow[e], 1.0), (on[e], r)], ComparisonOp::Ge, 0.0);
            // |theta_i - theta_j| <= angle_max + big (1 - on)
            problem.add_constraint(
                [(theta[i], 1.0), (theta[j], -1.0), (on[e], big)],
                ComparisonOp::Le,
                big + angle_max,
            );
            problem.add_constraint(
                [(theta[i], 1.0), (theta[j], -1.0), (on[e], -big)],
                ComparisonOp::Ge,
                -big - angle_max,
            );
        }
        for i in 0..n {
            // generation - demand = flow out - flow in
            let mut terms = vec![(gen[i], 1.0)];
            for (e, &(from, to, _, _)) in lines.iter().enumerate() {
                if from == i {
                    terms.push((flow[e], -1.0));
                } else if to == i {
                    terms.push((flow[e], 1.0));
                }
            }
            problem.add_constraint(terms, ComparisonOp::Eq, demand[i]);
        }
        let in_service: Vec<_> = on.iter().map(|&z| (z, 1.0)).collect();
        problem.add_constraint(in_service, ComparisonOp::Ge, (lines.len() - max_off) as f64);
        problem
    }

    /// <https://github.com/Specy/microlp/issues/48>: a switchable DC network
    /// (8 buses, 10 lines, at most one off) whose big-M rows spread the
    /// coefficients from 4e-2 to 1.1e3 must solve to its proven optimum,
    /// 23.339329. A dual pivot of 2.2e-10, zero in exact arithmetic, made the
    /// basis singular (`InternalError("Singular matrix")`).
    #[test]
    fn issue_48_switchable_dc_network_solves() {
        // (from, to, susceptance, rating)
        let lines = [
            (0, 1, 0.97, 0.52),
            (2, 4, 0.24, 1.11),
            (3, 5, 431.79, 0.55),
            (2, 6, 54.08, 0.77),
            (3, 7, 0.06, 1.22),
            (6, 1, 63.12, 0.84),
            (4, 1, 1108.6, 1.17),
            (1, 3, 0.34, 0.48),
            (5, 1, 538.81, 0.71),
            (3, 4, 0.04, 0.83),
        ];
        let demand = [0.4, 0.4, 0.85, 0.92, 0.19, 0.15, 0.52, 0.6];
        let gen_max = [0.53, 1.36, 0.95, 0.3, 0.5, 0.92, 0.22, 0.67];
        let gen_cost = [1.57, 8.12, 8.82, 8.04, 3.59, 2.49, 9.28, 8.04];
        let problem = switchable_dc_network(&lines, &demand, &gen_max, &gen_cost, 1);

        let sol = problem
            .solve()
            .unwrap_or_else(|e| panic!("a feasible, bounded MILP must solve, got {e:?}"))
            .into_solution()
            .unwrap_or_else(|i| panic!("must finish without limits, got {i:?}"));

        assert!(
            (sol.objective() - 23.339329).abs() < 1e-4,
            "objective {} does not match the proven optimum 23.339329",
            sol.objective()
        );
    }

    /// The switchable DC network the reproducer of issue #48 was reduced from
    /// (8 buses, 17 lines, at most 5 off), which also ended in
    /// `InternalError("Singular matrix")`: it must solve to its proven
    /// optimum, 21.8075893.
    #[test]
    fn issue_48_unreduced_instance_solves() {
        // (from, to, susceptance, rating)
        let lines = [
            (0, 1, 0.9686298722670136, 0.5159086902216787),
            (1, 2, 77.65672082044843, 0.4939928028623229),
            (2, 3, 10.169130409783925, 0.9171543544549055),
            (2, 4, 0.24353226941823863, 1.1142552065264542),
            (3, 5, 431.7932513885385, 0.5502874118216754),
            (2, 6, 54.07609451644704, 0.7703205477817769),
            (3, 7, 0.0570210914284091, 1.2198910114002925),
            (0, 3, 0.028219851232626894, 0.3341353177211553),
            (6, 1, 63.120711861451014, 0.8445073233521603),
            (5, 7, 3.038181146448185, 0.5597594843730125),
            (4, 1, 1108.6007058755886, 1.1718914389360113),
            (7, 2, 19.951279087561925, 0.6460380028021542),
            (1, 7, 0.679144011706049, 0.3342421133148527),
            (1, 3, 0.33597139084608224, 0.47623702164777887),
            (5, 1, 538.8110690717954, 0.7133186988309312),
            (1, 2, 723.1137345077842, 0.4867759587010371),
            (3, 4, 0.03831154932352043, 0.8318133029962747),
        ];
        let demand = [
            0.4036697662900818,
            0.3981077547694596,
            0.8454397395074632,
            0.9166091025923809,
            0.1949576733383801,
            0.14816136152591497,
            0.5207541467834025,
            0.6049229107789209,
        ];
        let gen_max = [
            0.5312683583858417,
            1.3560537746311734,
            0.949931326082028,
            0.29506776759372594,
            0.5011483872361722,
            0.9176571759886635,
            0.22366540186097444,
            0.6692481232625279,
        ];
        let gen_cost = [
            1.5654758428312983,
            8.12314026102617,
            8.822580909574132,
            8.037396275468748,
            3.5908103494711483,
            2.4903848261012254,
            9.275024069585516,
            8.03919882172724,
        ];
        let problem = switchable_dc_network(&lines, &demand, &gen_max, &gen_cost, 5);

        let sol = problem
            .solve()
            .unwrap_or_else(|e| panic!("a feasible, bounded MILP must solve, got {e:?}"))
            .into_solution()
            .unwrap_or_else(|i| panic!("must finish without limits, got {i:?}"));

        assert!(
            (sol.objective() - 21.8075893).abs() < 1e-4,
            "objective {} does not match the proven optimum 21.8075893",
            sol.objective()
        );
    }

    /// The minimal objective of the switchable network with these data,
    /// solved with presolve on or off; `Err` with the solve's error.
    fn switchable_dc_network_objective(
        lines: &[(usize, usize, f64, f64)],
        demand: &[f64],
        gen_max: &[f64],
        gen_cost: &[f64],
        max_off: usize,
        presolve: bool,
    ) -> Result<f64, crate::Error> {
        let options = crate::SolveOptions {
            presolve,
            ..crate::SolveOptions::default()
        };
        let solved =
            switchable_dc_network(lines, demand, gen_max, gen_cost, max_off).solve_with(options)?;
        Ok(solved
            .into_solution()
            .unwrap_or_else(|i| panic!("must finish without limits, got {i:?}"))
            .objective())
    }

    /// A switchable network like issue 48's (proven optimum 18.979188) whose
    /// lines of `1.05e-3` and `2e5` put big-M rows of very different scales
    /// into its bases. At two nodes the infeasibility proof gives a basic free
    /// bus angle a coefficient whose only term comes from a row whose exact
    /// multiplier is zero, left by the refinement as noise (`1e-46` against
    /// multipliers up to 4). Only the bound the refinement puts on the
    /// multipliers' error, their last correction (`3.9e-31`), counts it as
    /// zero; a floor relative to its terms, noise too, left the proofs void.
    #[test]
    fn a_switchable_network_whose_node_proofs_need_the_multipliers_error_solves() {
        let lines = [
            (1, 0, 26.2, 0.353),
            (2, 1, 0.209, 0.445),
            (3, 1, 22.1, 0.511),
            (4, 1, 200000.0, 0.758),
            (5, 4, 51.5, 0.517),
            (6, 2, 0.00105, 0.532),
            (7, 6, 5610.0, 0.689),
            (0, 2, 136.0, 0.562),
            (1, 3, 18.1, 0.706),
            (3, 7, 3.72, 0.93),
        ];
        let demand = [0.683, 1.01, 0.531, 0.274, 1.04, 0.464, 0.303, 0.189];
        let gen_max = [0.828, 0.41, 0.244, 0.451, 1.37, 0.488, 1.24, 0.342];
        let gen_cost = [5.57, 5.72, 8.87, 9.02, 1.21, 2.02, 5.8, 9.19];
        for presolve in [true, false] {
            let objective =
                switchable_dc_network_objective(&lines, &demand, &gen_max, &gen_cost, 2, presolve)
                    .unwrap_or_else(|e| {
                        panic!(
                            "presolve {presolve}: a feasible, bounded MILP must solve, got {e:?}"
                        )
                    });
            assert!(
                (objective - 18.979188).abs() < 1e-4,
                "presolve {presolve}: objective {objective} does not match the proven optimum \
                 18.979188"
            );
        }
    }

    /// An infeasible switchable network like issue 48's, with lines from
    /// `3.15e-3` to `4.13e5`. Its certificates give basic free bus angles
    /// coefficients that are refinement noise, from rows whose exact
    /// multipliers are zero, above any floor relative to their terms. Only
    /// the row refined twice brings them within the bound the refinement puts
    /// on the multipliers' error, its last correction; refined once, some lie
    /// beyond it, which voided the proofs and failed the solve.
    #[test]
    fn an_infeasible_switchable_network_whose_proof_needs_the_twice_refined_row() {
        let lines = [
            (1, 0, 0.17, 0.557),
            (2, 1, 0.00315, 1.15),
            (3, 2, 587.0, 0.374),
            (4, 3, 1.57, 0.519),
            (5, 3, 1150.0, 1.27),
            (6, 3, 31900.0, 0.984),
            (7, 6, 107000.0, 1.15),
            (5, 0, 0.00352, 1.28),
            (5, 6, 10.1, 0.823),
            (0, 1, 413000.0, 1.15),
        ];
        let demand = [0.537, 0.835, 0.245, 1.07, 1.09, 0.823, 0.775, 0.73];
        // A generator's capacity, not 1/pi.
        #[allow(clippy::approx_constant)]
        let gen_max = [0.683, 1.18, 0.38, 1.2, 0.827, 0.318, 1.3, 0.602];
        let gen_cost = [6.7, 8.07, 2.61, 8.44, 4.5, 5.87, 8.26, 4.92];
        for presolve in [true, false] {
            assert_eq!(
                switchable_dc_network_objective(&lines, &demand, &gen_max, &gen_cost, 2, presolve),
                Err(crate::Error::Infeasible),
                "presolve {presolve}"
            );
        }
    }

    /// A DC optimal power flow over `n` buses, its data drawn from a 64-bit
    /// LCG seeded with `seed`: lines on a ring with a chord every seventh
    /// bus, each with a susceptance and a flow within `cap` tied to the
    /// angles of its ends; per bus a free angle (bus 0's fixed at 0 with
    /// `fixed_reference`), a load, and a balance row whose diagonal is the
    /// `f64` sum of its lines' susceptances; a generator every fifth bus. It
    /// minimizes the cost of generation.
    fn dc_power_flow(n: usize, seed: u64, cap: f64, fixed_reference: bool) -> Problem {
        let mut state = seed;
        let mut draw = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut lines: Vec<(usize, usize)> = (0..n).map(|i| (i, (i + 1) % n)).collect();
        for i in (0..n).step_by(7) {
            let j = (i + n / 3) % n;
            let (a, b) = (i.min(j), i.max(j));
            if a != b && !lines.iter().any(|&(x, y)| (x.min(y), x.max(y)) == (a, b)) {
                lines.push((a, b));
            }
        }
        let susceptance: Vec<f64> = lines.iter().map(|_| 0.02 + 50.0 * draw()).collect();

        let mut problem = Problem::new(OptimizationDirection::Minimize);
        let angle: Vec<_> = (0..n)
            .map(|i| match i {
                0 if fixed_reference => problem.add_var(0.0, (0.0, 0.0)),
                _ => problem.add_var(0.0, (f64::NEG_INFINITY, f64::INFINITY)),
            })
            .collect();
        let flow: Vec<_> = lines
            .iter()
            .map(|_| problem.add_var(0.0, (-cap, cap)))
            .collect();
        let mut generator = vec![None; n];
        for i in (0..n).step_by(5) {
            generator[i] = Some(problem.add_var(1.0 + (i % 7) as f64 + draw(), (0.0, 20.0)));
        }
        let load: Vec<f64> = (0..n).map(|_| 0.5 + 3.0 * draw()).collect();

        for i in 0..n {
            let mut terms = Vec::new();
            let mut diagonal = 0.0;
            for (e, &(a, c)) in lines.iter().enumerate() {
                let other = if a == i {
                    c
                } else if c == i {
                    a
                } else {
                    continue;
                };
                diagonal += susceptance[e];
                terms.push((angle[other], -susceptance[e]));
            }
            terms.push((angle[i], diagonal));
            if let Some(g) = generator[i] {
                terms.push((g, -1.0));
            }
            problem.add_constraint(terms, ComparisonOp::Eq, -load[i]);
        }
        for (e, &(a, c)) in lines.iter().enumerate() {
            let b = susceptance[e];
            problem.add_constraint(
                [(flow[e], 1.0), (angle[a], -b), (angle[c], b)],
                ComparisonOp::Eq,
                0.0,
            );
        }
        problem
    }

    /// KNOWN LIMITATION (ARCHITECTURE §7.9): the DC power flow above over 77
    /// buses, its angles all free, so that they can all shift together, and
    /// each balance row's diagonal the `f64` sum of its lines' susceptances,
    /// so that the rows cancel the shift only up to rounding. The model as
    /// written is infeasible, and the dual simplex stalls ("dual simplex
    /// stalled"), presolve on and off, its working costs shifted by ever
    /// larger amounts. With bus 0's angle fixed, which removes the shift, the
    /// model is proven `Infeasible`, presolve on and off.
    #[test]
    #[cfg_attr(debug_assertions, ignore = "test is too slow in debug mode")]
    fn a_dc_power_flow_whose_angles_can_all_shift_together_is_a_known_limitation() {
        for presolve in [true, false] {
            let options = crate::SolveOptions {
                presolve,
                ..crate::SolveOptions::default()
            };
            let got = dc_power_flow(77, 2, 6.0, false).solve_with(options.clone());
            assert!(
                matches!(&got, Err(crate::Error::InternalError(m))
                    if m.contains("dual simplex stalled")),
                "free angles, presolve {presolve}: {:?}",
                got.map(|_| "solved")
            );
            let got = dc_power_flow(77, 2, 6.0, true).solve_with(options);
            assert_eq!(
                got.map(|_| "solved"),
                Err(crate::Error::Infeasible),
                "bus 0's angle fixed, presolve {presolve}"
            );
        }
    }

    /// A facility-location MILP: three sites opened by binaries through big-M
    /// rows, an integer var fixed at 12 and two dense side rows, its proven
    /// optimum 395. With presolve, a node's certificate combines two rows and
    /// a third whose exact multiplier is zero, left by the refinement as
    /// noise within its estimated error. That gave the non-basic `x11`,
    /// unbounded above, a coefficient beyond the round-off of its one-term
    /// sum, voiding every proof of the node. The solve failed loudly ("no var
    /// can repair row", from the slack basis too). Within its error estimate
    /// the multiplier counts as zero, and the node is proven infeasible.
    #[test]
    fn a_facility_milp_whose_node_proof_meets_a_multipliers_noise_solves() {
        let mut problem = Problem::new(OptimizationDirection::Minimize);
        let x0 = problem.add_integer_var(28.0, (0.0, 1.0));
        let x1 = problem.add_integer_var(5.0, (0.0, 1.0));
        let x2 = problem.add_integer_var(37.0, (0.0, 1.0));
        let x3 = problem.add_var(7.0, (0.0, 40.0));
        let x4 = problem.add_var(6.0, (0.0, 40.0));
        let x5 = problem.add_var(5.0, (0.0, 40.0));
        let x6 = problem.add_integer_var(8.0, (0.0, 40.0));
        let x7 = problem.add_var(9.0, (0.0, f64::INFINITY));
        let x8 = problem.add_var(8.0, (0.0, 40.0));
        let x9 = problem.add_var(4.0, (0.0, f64::INFINITY));
        let x10 = problem.add_integer_var(6.0, (12.0, 12.0));
        let x11 = problem.add_var(8.0, (0.0, f64::INFINITY));
        problem.add_constraint([(x3, 1.0), (x6, 1.0), (x9, 1.0)], ComparisonOp::Eq, 25.0);
        problem.add_constraint([(x4, 1.0), (x7, 1.0), (x10, 1.0)], ComparisonOp::Eq, 15.0);
        problem.add_constraint([(x5, 1.0), (x8, 1.0), (x11, 1.0)], ComparisonOp::Eq, 18.0);
        problem.add_constraint(
            [(x3, 1.0), (x4, 1.0), (x5, 1.0), (x0, -1000.0)],
            ComparisonOp::Le,
            0.0,
        );
        problem.add_constraint(
            [(x6, 1.0), (x7, 1.0), (x8, 1.0), (x1, -10000.0)],
            ComparisonOp::Le,
            0.0,
        );
        problem.add_constraint([(x6, 1.0), (x1, -25.0)], ComparisonOp::Le, 0.0);
        problem.add_constraint([(x7, 1.0), (x1, -15.0)], ComparisonOp::Le, 0.0);
        problem.add_constraint([(x8, 1.0), (x1, -18.0)], ComparisonOp::Le, 0.0);
        problem.add_constraint(
            [(x9, 1.0), (x10, 1.0), (x11, 1.0), (x2, -5000.0)],
            ComparisonOp::Le,
            0.0,
        );
        problem.add_constraint(
            [
                (x0, -1.0),
                (x2, -2.0),
                (x3, 1.0),
                (x4, -1.0),
                (x6, -3.0),
                (x10, 1.0),
                (x11, -1.0),
            ],
            ComparisonOp::Eq,
            -18.0,
        );
        problem.add_constraint(
            [
                (x0, 1.0),
                (x1, -2.0),
                (x2, 2.0),
                (x3, 3.0),
                (x4, -3.0),
                (x6, -1.0),
                (x7, -3.0),
            ],
            ComparisonOp::Le,
            -16.5,
        );
        for presolve in [true, false] {
            let options = crate::SolveOptions {
                presolve,
                ..crate::SolveOptions::default()
            };
            let objective = problem
                .solve_with(options)
                .unwrap_or_else(|e| {
                    panic!("presolve {presolve}: a feasible MILP must solve: {e:?}")
                })
                .into_solution()
                .unwrap_or_else(|i| panic!("presolve {presolve}: must finish, got {i:?}"))
                .objective();
            assert!(
                (objective - 395.0).abs() < 1e-6,
                "presolve {presolve}: objective {objective}, the proven optimum 395"
            );
        }
    }

    /// An infeasible LP reduced from a node-like LP of the fuzz set: with `x5`
    /// fixed at `-6` and `x1 >= 6.81`, the second row needs `x9 >= 7.22`,
    /// beyond its upper bound `7.11` (the rows must be relaxed by `0.43` to
    /// admit a point). The proof of the basic `x1`'s row combines the second
    /// row with three whose multipliers, zero for the exact multipliers, the
    /// refinement leaves as noise within their error estimates. Their terms
    /// gave a non-basic var with an infinite bound a coefficient far beyond
    /// the round-off of its sum, which voided every proof: the solve failed
    /// loudly ("no var can repair row", from the slack basis too), presolve
    /// on and off. Within their error estimates the multipliers count as zero,
    /// and the second row alone proves the model infeasible.
    #[test]
    fn an_lp_whose_proof_meets_multipliers_noise_is_proven_infeasible() {
        let inf = f64::INFINITY;
        let mut problem = Problem::new(OptimizationDirection::Maximize);
        let x0 = problem.add_var(-4.0, (-inf, inf));
        let x1 = problem.add_var(-1.0, (6.806304608602744, inf));
        let x2 = problem.add_var(6.58, (-11.505993738408385, 3.872839252966248));
        let x3 = problem.add_var(5.0, (4.3368374636645655, 11.28552706260551));
        let x4 = problem.add_var(2.0, (0.38879819010476036, 11.367911428145554));
        let x5 = problem.add_var(6.0, (-6.0, -6.0));
        let x6 = problem.add_var(-2.0, (-8.258941061706652, inf));
        let x7 = problem.add_var(-1.35, (-9.460686926088817, -0.21420528771774006));
        let x8 = problem.add_var(-9.95, (6.295856601844321, inf));
        let x9 = problem.add_var(-5.66, (-3.4992901284970337, 7.109192961979099));
        let x10 = problem.add_var(-2.47, (-inf, inf));
        let x11 = problem.add_var(3.0, (2.0, 5.0));
        problem.add_constraint(
            [(x6, -6.47), (x10, -8.23)],
            ComparisonOp::Le,
            181.77374514389683,
        );
        problem.add_constraint(
            [(x1, -0.09), (x5, 6.0), (x9, 4.0)],
            ComparisonOp::Eq,
            -7.742812100546735,
        );
        problem.add_constraint(
            [(x0, -7.0), (x4, -2.5), (x7, -7.0), (x10, 4.89), (x11, 2.47)],
            ComparisonOp::Eq,
            90.60902210536591,
        );
        problem.add_constraint(
            [(x1, -6.43), (x2, -8.24), (x4, 5.0)],
            ComparisonOp::Le,
            -33.21493975607508,
        );
        problem.add_constraint(
            [(x3, 4.0), (x8, -8.0)],
            ComparisonOp::Eq,
            -19.507672166524216,
        );
        problem.add_constraint([(x0, -5.0), (x9, 1.0)], ComparisonOp::Ge, 68.57567901920862);
        problem.add_constraint(
            [(x0, -4.0), (x3, -5.02), (x9, -4.86)],
            ComparisonOp::Ge,
            -28.038374476146593,
        );
        for presolve in [true, false] {
            let options = crate::SolveOptions {
                presolve,
                ..crate::SolveOptions::default()
            };
            assert_eq!(
                problem.solve_with(options).map(|_| ()),
                Err(crate::Error::Infeasible),
                "presolve {presolve}"
            );
        }
    }

    /// `x0 + x1 + ... + x300 >= 2^50 + 75`, `x0` fixed at `2^50` and the
    /// other `x` at `0.12500001`, and with `with_y` a var `y ∈ [0, 100]` in
    /// the row at cost one (`x*` puts it at `37.5`). The `x` leave the row
    /// `37.5` short, beyond its contract of `22.5` (the round-off floor of its
    /// magnitude) and the room their bound tolerances add. A plain sum in the
    /// written order rounds each `0.12500001` it adds to `2^50` up to `0.25`,
    /// the spacing of `f64` there, and finds the row held exactly.
    fn long_row_short_of_its_contract(with_y: bool) -> Model {
        let h = 2f64.powi(50);
        let n = 300;
        let fixed = |value: f64| Var {
            obj: 0.0,
            lo: value,
            hi: value,
            integer: false,
        };
        let mut vars = vec![fixed(h)];
        vars.extend((0..n).map(|_| fixed(0.12500001)));
        let mut xstar: Vec<f64> = vars.iter().map(|v| v.lo).collect();
        if with_y {
            vars.push(Var {
                obj: 1.0,
                lo: 0.0,
                hi: 100.0,
                integer: false,
            });
            xstar.push(37.5);
        }
        let row = Row {
            terms: (0..vars.len()).map(|j| (j, 1.0)).collect(),
            op: ComparisonOp::Ge,
            rhs: h + 0.25 * n as f64,
        };
        let model = Model {
            direction: OptimizationDirection::Minimize,
            vars,
            rows: vec![row],
            xstar,
        };
        assert!(
            within_recommended_range(&model),
            "fixture error: the model must lie within the recommended range"
        );
        model
    }

    /// The solver's constructor summed the row of
    /// [`long_row_short_of_its_contract`] in plain `f64`, where the row check
    /// sums a row that long in compensated arithmetic, and took the slack
    /// basis for verified: the solve ended at once, and the answer check
    /// failed loudly, the row missed by `37.5`. The model is `Infeasible`,
    /// presolve on and off.
    #[test]
    fn a_long_row_is_judged_at_construction_as_the_row_check_judges_it() {
        let (problem, _) = long_row_short_of_its_contract(false).build();
        for presolve in [true, false] {
            let result = problem.solve_with(crate::SolveOptions {
                presolve,
                ..crate::SolveOptions::default()
            });
            assert_eq!(
                result.map(|_| "solved"),
                Err(crate::Error::Infeasible),
                "presolve {presolve}"
            );
        }
    }

    /// [`long_row_short_of_its_contract`] with `y` to make up the row's
    /// shortfall: the starting vertex misses the row, and the solve repairs
    /// it, presolve on and off.
    #[test]
    fn a_long_row_the_starting_vertex_misses_is_repaired() {
        let model = long_row_short_of_its_contract(true);
        assert_solves_within_contract(&model);
        assert_solves_within_contract_without_presolve(&model);
    }

    /// The row an edit adds to an LP is scaled by the column factors of the
    /// rows before it: `x` scaled for `1e-200 x >= 1e-200` makes the
    /// coefficient of the added `1e200 x <= 5e200` infinite (`y` beside it in
    /// the second model, presolve on). The engine cannot hold the row: an
    /// `InternalError`, where its arithmetic once answered `Infeasible` on
    /// this feasible model.
    #[test]
    fn an_added_row_the_column_scales_overflow_is_an_internal_error() {
        let mut problem = Problem::new(OptimizationDirection::Minimize);
        let x = problem.add_var(1.0, (0.0, 10.0));
        problem.add_constraint([(x, 1e-200)], ComparisonOp::Ge, 1e-200);
        let options = crate::SolveOptions {
            presolve: false,
            ..crate::SolveOptions::default()
        };
        let solved = problem
            .solve_with(options)
            .unwrap()
            .into_solution()
            .unwrap();
        let edited = solved.add_constraint([(x, 1e200)], ComparisonOp::Le, 5e200);
        assert!(
            matches!(&edited, Err(crate::Error::InternalError(m)) if m.contains("not finite once scaled")),
            "{:?}",
            edited.map(|_| "solved")
        );

        let mut problem = Problem::new(OptimizationDirection::Maximize);
        let x = problem.add_var(1.0, (0.0, 10.0));
        let y = problem.add_var(1.0, (0.0, 10.0));
        problem.add_constraint([(x, 1e-200), (y, 1e-200)], ComparisonOp::Le, 3e-200);
        let solved = problem.solve().unwrap().into_solution().unwrap();
        let edited = solved.add_constraint([(x, 1e200), (y, 1.0)], ComparisonOp::Le, 1e200);
        assert!(
            matches!(&edited, Err(crate::Error::InternalError(m)) if m.contains("not finite once scaled")),
            "{:?}",
            edited.map(|_| "solved")
        );
    }

    /// Fixing `x` at `1e300` where its column factor is `2^-997`, for the row
    /// `1e300 x <= 1e300`: the bound overflows the engine's units. An
    /// `InternalError` that says so, where the engine once took the var as
    /// fixed at infinity.
    #[test]
    fn a_fix_the_column_scale_overflows_is_an_internal_error() {
        let mut problem = Problem::new(OptimizationDirection::Maximize);
        let x = problem.add_var(1.0, (0.0, f64::INFINITY));
        problem.add_constraint([(x, 1e300)], ComparisonOp::Le, 1e300);
        let solved = problem.solve().unwrap().into_solution().unwrap();
        let fixed = solved.fix_var(x, 1e300);
        assert!(
            matches!(&fixed, Err(crate::Error::InternalError(m)) if m.contains("cannot take the bounds")),
            "{:?}",
            fixed.map(|_| "solved")
        );
    }

    /// Coefficient tightening rewrites `y`'s big-M coefficient in
    /// `5e307 y + a z3 <= 1e307`; the fixing of `z3` at `-2^31` folds a term
    /// of `-1.3e308` into the row, whose magnitude then overflows `f64`, and
    /// the rewrite's bound with it (it was emitted NaN). The row goes back as
    /// written, and the model, feasible at `y = 1`, solves as with presolve
    /// off.
    #[test]
    fn a_rewrite_whose_bound_overflows_keeps_the_row_as_written() {
        let mut problem = Problem::new(OptimizationDirection::Minimize);
        let y = problem.add_binary_var(-1.0);
        let z1 = problem.add_integer_var(0.0, (0.0, 5.0));
        let z2 = problem.add_integer_var(0.0, (0.0, 5.0));
        let z3 = problem.add_integer_var(0.0, (i32::MIN as f64, 0.0));
        let a = 1.3e308 / 2147483648.0;
        problem.add_constraint([(y, 5e307), (z3, a)], ComparisonOp::Le, 1e307);
        problem.add_constraint([(z2, 1.0), (z1, -1.0)], ComparisonOp::Ge, -1.0);
        problem.add_constraint([(z3, 1.0), (z2, -1.0)], ComparisonOp::Ge, -2147483649.0);
        for presolve in [true, false] {
            let options = crate::SolveOptions {
                presolve,
                ..crate::SolveOptions::default()
            };
            let solution = problem
                .solve_with(options)
                .unwrap()
                .into_solution()
                .unwrap();
            assert_eq!(
                solution.status(),
                crate::SolutionStatus::Optimal,
                "presolve {presolve}"
            );
            assert_eq!(solution.objective(), -1.0, "presolve {presolve}");
        }
    }

    /// A node LP whose objective cannot be evaluated in `f64`, its terms
    /// (costs times values) or their sum overflowing, bounds nothing: an
    /// `InternalError` that says so, where the search pruned and ordered its
    /// nodes by it.
    /// - `max 1e300 x + 1e300 y` s.t. `2x + 2y <= 7` and `x - y <= 0.5`, `x`
    ///   and `y` integers over the `i32` range. The root LP ends at
    ///   `(-2147483643.5, 2147483647)`, whose objective is `3.5e300`, but its
    ///   terms, some `2e309`, overflow `f64`, and their sum is not a number.
    /// - Three binaries costing `1e308` each. The root LP ends at
    ///   `(1, 1, 1)`, whose terms are finite and whose sum is not.
    /// - `max 5e306 (-x + 7y + 2z)` s.t. `-2x + 3y + 2z >= -13.5`,
    ///   `-3x + 2z >= 5.5` and `x - 3y - z >= 13`, integers `x` in
    ///   `[-3, 0]`, `y` in `[-6, -5]` and `z` in `[-6, 5]`. The optimum is
    ///   `-1.6e308` at `(0, -6, 5)`; the answer was `-1.65e308` at
    ///   `(-2, -5, 0)`, as optimal.
    /// - `max 5e306 (-10x + 11y + 2z)` s.t. `x - y - 2z <= 9.5`,
    ///   `3x - 2y + 2z >= 5` and `2x - 3y - z >= 3`, integers `x` in
    ///   `[2, 4]`, `y` in `[1, 3]` and `z` in `[-1, 5]`. The root LP's
    ///   objective is finite and a later node's is not. The optimum is
    ///   `-9.5e307` at `(3, 1, 0)`.
    #[test]
    fn a_node_whose_objective_overflows_is_an_internal_error() {
        let mut terms = Problem::new(OptimizationDirection::Maximize);
        let x = terms.add_integer_var(1e300, (i32::MIN as f64, i32::MAX as f64));
        let y = terms.add_integer_var(1e300, (i32::MIN as f64, i32::MAX as f64));
        terms.add_constraint([(x, 2.0), (y, 2.0)], ComparisonOp::Le, 7.0);
        terms.add_constraint([(x, 1.0), (y, -1.0)], ComparisonOp::Le, 0.5);
        let mut sum = Problem::new(OptimizationDirection::Maximize);
        let b: Vec<_> = (0..3).map(|_| sum.add_binary_var(1e308)).collect();
        sum.add_constraint([(b[0], 1.0), (b[1], 1.0)], ComparisonOp::Le, 2.0);
        sum.add_constraint([(b[1], 1.0), (b[2], 1.0)], ComparisonOp::Le, 2.0);
        let mut at_the_root = Problem::new(OptimizationDirection::Maximize);
        let x = at_the_root.add_integer_var(-5e306, (-3.0, 0.0));
        let y = at_the_root.add_integer_var(3.5e307, (-6.0, -5.0));
        let z = at_the_root.add_integer_var(1e307, (-6.0, 5.0));
        at_the_root.add_constraint([(x, -2.0), (y, 3.0), (z, 2.0)], ComparisonOp::Ge, -13.5);
        at_the_root.add_constraint([(x, -3.0), (z, 2.0)], ComparisonOp::Ge, 5.5);
        at_the_root.add_constraint([(x, 1.0), (y, -3.0), (z, -1.0)], ComparisonOp::Ge, 13.0);
        let mut below_the_root = Problem::new(OptimizationDirection::Maximize);
        let x = below_the_root.add_integer_var(-5e307, (2.0, 4.0));
        let y = below_the_root.add_integer_var(5.5e307, (1.0, 3.0));
        let z = below_the_root.add_integer_var(1e307, (-1.0, 5.0));
        below_the_root.add_constraint([(x, 1.0), (y, -1.0), (z, -2.0)], ComparisonOp::Le, 9.5);
        below_the_root.add_constraint([(x, 3.0), (y, -2.0), (z, 2.0)], ComparisonOp::Ge, 5.0);
        below_the_root.add_constraint([(x, 2.0), (y, -3.0), (z, -1.0)], ComparisonOp::Ge, 3.0);
        let problems = [
            ("terms", &terms),
            ("sum", &sum),
            ("at the root", &at_the_root),
            ("below the root", &below_the_root),
        ];
        for (name, problem) in problems {
            for presolve in [true, false] {
                let options = crate::SolveOptions {
                    presolve,
                    ..crate::SolveOptions::default()
                };
                let got = problem.solve_with(options);
                assert!(
                    matches!(&got, Err(crate::Error::InternalError(m))
                        if m.contains("the objective of a branch & bound node's LP solution \
                            cannot be evaluated in f64: its terms (costs times values) or their \
                            sum overflow")),
                    "{name}, presolve {presolve}: {:?}",
                    got.map(|outcome| outcome.solution().map(|s| s.objective()))
                );
            }
        }
    }

    /// `max 5e306 (11x - 13y + 5z)` s.t. `-3x + 3y - z >= 2`,
    /// `x - 3y + 3z <= -6.5` and `-2y + 2z <= -1.5`, integers `x` in
    /// `[-1, 2]`, `y` in `[-2, 3]` and `z` in `[-5, -2]`: the optimum is
    /// `-5e307` at `(-1, -2, -5)`, found without a node whose objective
    /// overflows. The answer was `-6e307` at `(0, -1, -5)`, as optimal, read
    /// off a node whose objective had overflowed.
    #[test]
    fn an_optimum_near_the_overflow_is_found_where_no_node_overflows() {
        let mut problem = Problem::new(OptimizationDirection::Maximize);
        let x = problem.add_integer_var(5.5e307, (-1.0, 2.0));
        let y = problem.add_integer_var(-6.5e307, (-2.0, 3.0));
        let z = problem.add_integer_var(2.5e307, (-5.0, -2.0));
        problem.add_constraint([(x, -3.0), (y, 3.0), (z, -1.0)], ComparisonOp::Ge, 2.0);
        problem.add_constraint([(x, 1.0), (y, -3.0), (z, 3.0)], ComparisonOp::Le, -6.5);
        problem.add_constraint([(y, -2.0), (z, 2.0)], ComparisonOp::Le, -1.5);
        for presolve in [true, false] {
            let options = crate::SolveOptions {
                presolve,
                ..crate::SolveOptions::default()
            };
            let outcome = problem.solve_with(options).unwrap();
            let solution = outcome.solution().unwrap();
            assert_eq!(
                solution.status(),
                crate::SolutionStatus::Optimal,
                "presolve {presolve}"
            );
            assert_eq!(
                [solution[x], solution[y], solution[z]],
                [-1.0, -2.0, -5.0],
                "presolve {presolve}"
            );
            assert!(
                (solution.objective() / -5e307 - 1.0).abs() < 1e-12,
                "presolve {presolve}: objective {:e}",
                solution.objective()
            );
        }
    }

    /// The LP of [`a_node_whose_objective_overflows_is_an_internal_error`]
    /// over reals ends at `(-2147483643.5, 2147483647)`, whose objective is
    /// `3.5e300` but whose terms overflow `f64`, their sum not a number; the
    /// optimum of `max 1e308 x + 1e308 y` s.t. `x + y <= 15` over `[0, 10]`,
    /// `1.5e309`, lies beyond `f64`; and `max 1e308 (x + y + z)` over
    /// `[0, 1]` ends at `(1, 1, 1)`, whose terms are finite and whose sum is
    /// not. Each answer is an `InternalError` that says so, where it was
    /// `Optimal` with the objective NaN or inf.
    #[test]
    fn an_lp_answer_whose_objective_overflows_is_an_internal_error() {
        let mut open_face = Problem::new(OptimizationDirection::Maximize);
        let i32_range = (i32::MIN as f64, i32::MAX as f64);
        let x = open_face.add_var(1e300, i32_range);
        let y = open_face.add_var(1e300, i32_range);
        open_face.add_constraint([(x, 2.0), (y, 2.0)], ComparisonOp::Le, 7.0);
        open_face.add_constraint([(x, 1.0), (y, -1.0)], ComparisonOp::Le, 0.5);
        let mut beyond = Problem::new(OptimizationDirection::Maximize);
        let x = beyond.add_var(1e308, (0.0, 10.0));
        let y = beyond.add_var(1e308, (0.0, 10.0));
        beyond.add_constraint([(x, 1.0), (y, 1.0)], ComparisonOp::Le, 15.0);
        let mut sum = Problem::new(OptimizationDirection::Maximize);
        let v: Vec<_> = (0..3).map(|_| sum.add_var(1e308, (0.0, 1.0))).collect();
        sum.add_constraint(
            [(v[0], 1.0), (v[1], 1.0), (v[2], 1.0)],
            ComparisonOp::Le,
            3.0,
        );
        for problem in [open_face, beyond, sum] {
            for presolve in [true, false] {
                let options = crate::SolveOptions {
                    presolve,
                    ..crate::SolveOptions::default()
                };
                let got = problem.solve_with(options);
                assert!(
                    matches!(&got, Err(crate::Error::InternalError(m))
                        if m.contains("the objective of the LP solution cannot be evaluated \
                            in f64: its terms (costs times values) or their sum overflow")),
                    "presolve {presolve}: {:?}",
                    got.map(|_| "solved")
                );
            }
        }
    }
}
