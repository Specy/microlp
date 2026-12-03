//! The bounds [`Problem::add_integer_var`] takes.
//!
//! An infinite bound leaves its side open: the ray is answered `Unbounded`, a
//! free integer bounded by the rows is solved, and the search branches on
//! such a variable. `i32::MAX` stays a finite bound like any other (the
//! suite's `milp/huge-int-bound` pins that). A fractional bound is tightened
//! inward, except that one within rounding noise of a whole number is taken
//! as that number. An empty range is infeasible, and a NaN or inverted
//! infinite bound is refused.

use crate::{ComparisonOp, Error, OptimizationDirection, Problem, SolveOptions, SolveOutcome};

const INF: f64 = f64::INFINITY;

fn solve(p: &Problem, presolve: bool) -> Result<SolveOutcome, Error> {
    p.solve_with(SolveOptions {
        presolve,
        node_limit: Some(10_000),
        ..SolveOptions::default()
    })
}

fn objective(p: &Problem, presolve: bool) -> f64 {
    match solve(p, presolve) {
        Ok(SolveOutcome::Solution(s)) => s.objective(),
        other => panic!("presolve {presolve}: expected a solution, got {other:?}"),
    }
}

/// `max n` over an integer `n >= 0` with no upper bound and no row: the
/// objective improves forever.
#[test]
fn an_integer_ray_with_no_row_is_unbounded() {
    let mut p = Problem::new(OptimizationDirection::Maximize);
    p.add_integer_var(1.0, (0.0, INF));
    for presolve in [true, false] {
        assert!(
            matches!(solve(&p, presolve), Err(Error::Unbounded)),
            "presolve {presolve}"
        );
    }
}

/// The same ray through the rows, the shape of popso's `unbdmilp` family:
/// `max x + y` with `x - y <= 1.5`, `y - x <= 2.5` over integers `x, y >= 0`
/// has the integral ray `(1, 1)`. With `i32::MAX` bounds the search instead
/// proves a finite optimum near `2^32`; with infinite bounds it is unbounded.
#[test]
fn an_integer_ray_through_rows_is_unbounded() {
    let mut p = Problem::new(OptimizationDirection::Maximize);
    let x = p.add_integer_var(1.0, (0.0, INF));
    let y = p.add_integer_var(1.0, (0.0, INF));
    p.add_constraint(&[(x, 1.0), (y, -1.0)], ComparisonOp::Le, 1.5);
    p.add_constraint(&[(x, -1.0), (y, 1.0)], ComparisonOp::Le, 2.5);
    for presolve in [true, false] {
        assert!(
            matches!(solve(&p, presolve), Err(Error::Unbounded)),
            "presolve {presolve}"
        );
    }

    // `i32::MAX` is a finite bound: the search stops there.
    let mut q = Problem::new(OptimizationDirection::Maximize);
    let x = q.add_integer_var(1.0, (0.0, i32::MAX as f64));
    let y = q.add_integer_var(1.0, (0.0, i32::MAX as f64));
    q.add_constraint(&[(x, 1.0), (y, -1.0)], ComparisonOp::Le, 1.5);
    q.add_constraint(&[(x, -1.0), (y, 1.0)], ComparisonOp::Le, 2.5);
    let z = objective(&q, true);
    assert!(z > 4.0e9, "objective {z}");
}

/// A free integer bounded only by rows: `min x` with `x >= -3.5` gives `-3`,
/// `max x` with `x <= 7.25` gives `7`, from both sides of zero.
#[test]
fn a_free_integer_bounded_by_rows_is_solved() {
    for presolve in [true, false] {
        let mut p = Problem::new(OptimizationDirection::Minimize);
        let x = p.add_integer_var(1.0, (-INF, INF));
        p.add_constraint(&[(x, 1.0)], ComparisonOp::Ge, -3.5);
        assert_eq!(objective(&p, presolve), -3.0, "presolve {presolve}");

        let mut p = Problem::new(OptimizationDirection::Maximize);
        let x = p.add_integer_var(1.0, (-INF, INF));
        let y = p.add_var(0.0, (0.0, 1.0));
        p.add_constraint(&[(x, 2.0), (y, 1.0)], ComparisonOp::Le, 14.5);
        assert_eq!(objective(&p, presolve), 7.0, "presolve {presolve}");
    }
}

/// The search branches on variables with an infinite bound: `min x + y` with
/// `2x + 2y >= 3` over integers `x, y >= 0` has LP optimum `1.5` and integer
/// optimum `2`; `min x - y` with `3x - 2y >= 1.5`, `x <= 10` needs branching
/// on a free integer on both sides.
#[test]
fn the_search_branches_on_integers_with_infinite_bounds() {
    for presolve in [true, false] {
        let mut p = Problem::new(OptimizationDirection::Minimize);
        let x = p.add_integer_var(1.0, (0.0, INF));
        let y = p.add_integer_var(1.0, (0.0, INF));
        p.add_constraint(&[(x, 2.0), (y, 2.0)], ComparisonOp::Ge, 3.0);
        assert_eq!(objective(&p, presolve), 2.0, "presolve {presolve}");

        // y <= (3x - 1.5) / 2 and x <= 10: x = 10 gives y <= 14.25, so y = 14
        // and x - y = -4.
        let mut p = Problem::new(OptimizationDirection::Minimize);
        let x = p.add_integer_var(1.0, (-INF, 10.0));
        let y = p.add_integer_var(-1.0, (-INF, INF));
        p.add_constraint(&[(x, 3.0), (y, -2.0)], ComparisonOp::Ge, 1.5);
        assert_eq!(objective(&p, presolve), -4.0, "presolve {presolve}");
    }
}

/// A fractional bound is tightened inward: `(-32.3, 50.5)` is `[-32, 50]`,
/// so `min x` gives `-32` and `max x` gives `50`.
#[test]
fn a_fractional_bound_is_tightened_inward() {
    for presolve in [true, false] {
        for (direction, expected) in [
            (OptimizationDirection::Minimize, -32.0),
            (OptimizationDirection::Maximize, 50.0),
        ] {
            let mut p = Problem::new(direction);
            p.add_integer_var(1.0, (-32.3, 50.5));
            assert_eq!(
                objective(&p, presolve),
                expected,
                "presolve {presolve}, {direction:?}"
            );
        }
    }
}

/// A large fractional bound is tightened inward too: the slack for rounding
/// noise grows with the bound's size but stays the crate's round-off floor
/// (`1e-14` of it), so at `1e12` it is `0.01`, far below a half.
#[test]
fn a_large_fractional_bound_is_tightened_inward() {
    for presolve in [true, false] {
        let mut p = Problem::new(OptimizationDirection::Minimize);
        p.add_integer_var(1.0, (1e12 + 0.25, 2e12));
        assert_eq!(objective(&p, presolve), 1e12 + 1.0, "presolve {presolve}");

        let mut p = Problem::new(OptimizationDirection::Maximize);
        p.add_integer_var(1.0, (0.0, 1e12 - 0.25));
        assert_eq!(objective(&p, presolve), 1e12 - 1.0, "presolve {presolve}");
    }
}

/// A computed bound a rounding error off a whole number is that number, not
/// the next one inward: `(0.1 + 0.2) * 10.0` is `3.0000000000000004`, and a lower
/// bound there still admits `x = 3`. The same holds for an upper bound just
/// below a whole number, and for a large bound off by a few units in the last
/// place.
#[test]
fn a_bound_within_rounding_noise_is_not_tightened() {
    let three = (0.1 + 0.2) * 10.0;
    assert!(three > 3.0, "the test needs a bound just above 3");
    let seven = 0.7 / 0.1;
    assert!(seven < 7.0, "the test needs a bound just below 7");
    let big = 1e11 * (1.0 + 4.0 * f64::EPSILON);
    assert!(big > 1e11, "the test needs a bound just above 1e11");
    for presolve in [true, false] {
        let mut p = Problem::new(OptimizationDirection::Minimize);
        p.add_integer_var(1.0, (three, 10.0));
        assert_eq!(objective(&p, presolve), 3.0, "presolve {presolve}");

        let mut p = Problem::new(OptimizationDirection::Maximize);
        p.add_integer_var(1.0, (0.0, seven));
        assert_eq!(objective(&p, presolve), 7.0, "presolve {presolve}");

        let mut p = Problem::new(OptimizationDirection::Minimize);
        p.add_integer_var(1.0, (big, 2e11));
        assert_eq!(objective(&p, presolve), 1e11, "presolve {presolve}");
    }
}

/// A range with no whole number in it is infeasible: `(0.4, 0.6)` and
/// `(2.5, 2.5)` both cross once tightened.
#[test]
fn an_integer_empty_range_is_infeasible() {
    for bounds in [(0.4, 0.6), (2.5, 2.5), (-1.9, -1.1)] {
        for presolve in [true, false] {
            let mut p = Problem::new(OptimizationDirection::Minimize);
            p.add_integer_var(1.0, bounds);
            assert!(
                matches!(solve(&p, presolve), Err(Error::Infeasible)),
                "bounds {bounds:?}, presolve {presolve}"
            );
        }
    }
}

/// A NaN bound, or a `min` of `+inf` or a `max` of `-inf`, is refused at
/// solve time, as for a real variable.
#[test]
fn a_nan_or_inverted_infinite_bound_is_refused() {
    for bounds in [(f64::NAN, 3.0), (0.0, f64::NAN), (INF, INF), (-INF, -INF)] {
        let mut p = Problem::new(OptimizationDirection::Minimize);
        p.add_integer_var(1.0, bounds);
        assert!(
            matches!(p.solve(), Err(Error::InvalidOperation(_))),
            "bounds {bounds:?}"
        );
    }
}
