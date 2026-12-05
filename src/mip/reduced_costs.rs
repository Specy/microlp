//! Reduced-cost tightening: the values of its integer vars that a node's LP
//! optimum and the incumbent rule out for the node's subtree.
//!
//! At the optimum a non-basic var at a bound, with reduced cost `d` on its
//! dual feasible side, adds `|d|` to the objective per unit it moves off the
//! bound, and no other var takes it back. With `c` that reduced cost less
//! its tolerance (`Solver::cost_off_bound`), a point of the node `s` units
//! off has objective at least `bound + c s`, `bound` the node's bound for
//! the points that meet its rows and bounds exactly (the LP objective less
//! the dual slack, `Solver::dual_slack`). An integer var moves by whole
//! steps, so from the first step whose bound reaches the cutoff on, every
//! value is one of a node the search would prune by its bound
//! (`super::dominated`), and the var's range in the children ends before it.

use super::cutoff;
use super::state::MipState;
use crate::solver::INFINITE_BOUND;
use crate::VarDomain;

/// The bounds `(var, lo, hi)`, in var order, of each integer var whose range
/// the solver's current optimum, a node LP's, and the incumbent cut short:
/// its bounds in force with the far one moved in. Empty without an incumbent.
pub(super) fn tightened_bounds(state: &MipState) -> Vec<(usize, f64, f64)> {
    let Some(incumbent) = &state.incumbent else {
        return Vec::new();
    };
    let cutoff = cutoff(incumbent.objective, state.options.tolerances.prune_epsilon);
    let solver = &state.solver;
    let bound = solver.cur_obj_val - solver.dual_slack();
    let mut tightened = Vec::new();
    for (var, domain) in solver.orig_var_domains.iter().enumerate() {
        if !matches!(domain, VarDomain::Integer | VarDomain::Boolean) {
            continue;
        }
        let Some((cost, at_lower)) = solver.cost_off_bound(var) else {
            continue;
        };
        let (lo, hi) = solver.get_var_bounds(var);
        // No bound is set where one counts as infinite.
        let range = if at_lower {
            hi.min(INFINITE_BOUND) - lo
        } else {
            hi - lo.max(-INFINITE_BOUND)
        };
        let Some(step) = first_excluded_step(bound, cost, cutoff, range) else {
            continue;
        };
        tightened.push(if at_lower {
            (var, lo, lo + (step - 1.0))
        } else {
            (var, hi - (step - 1.0), hi)
        });
    }
    tightened
}

/// A whole number of steps `s >= 1` with `bound + cost * s >= cutoff` as
/// computed, the least one or the one after it, or `None` where it exceeds
/// `range` or there is none to name (an operand that is not a number, a
/// bound of `-∞`, a cutoff of `+∞`). `cost` is positive and finite, so every
/// step after it reaches the cutoff too.
fn first_excluded_step(bound: f64, cost: f64, cutoff: f64, range: f64) -> Option<f64> {
    let reaches = |step: f64| bound + cost * step >= cutoff;
    let mut step = ((cutoff - bound) / cost).ceil().max(1.0);
    // The round-off of the quotient can leave it one short.
    if !reaches(step) {
        step += 1.0;
    }
    (step.is_finite() && step <= range && reaches(step)).then_some(step)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_excluded_step_is_the_first_whose_bound_reaches_the_cutoff() {
        assert_eq!(first_excluded_step(10.0, 2.0, 15.0, 9.0), Some(3.0));
        // A bound on the cutoff reaches it.
        assert_eq!(first_excluded_step(10.0, 2.0, 14.0, 9.0), Some(2.0));
        // The var's own value is never excluded.
        assert_eq!(first_excluded_step(10.0, 2.0, 10.5, 9.0), Some(1.0));
        assert_eq!(first_excluded_step(10.0, 2.0, 15.0, 3.0), Some(3.0));
        assert_eq!(first_excluded_step(10.0, 2.0, 15.0, 2.0), None);
        assert_eq!(
            first_excluded_step(10.0, 2.0, 15.0, f64::INFINITY),
            Some(3.0)
        );
    }

    #[test]
    fn nothing_is_excluded_on_a_bound_that_says_nothing() {
        let inf = f64::INFINITY;
        for (bound, cost, cutoff) in [
            (-inf, 2.0, 15.0),
            (f64::NAN, 2.0, 15.0),
            (10.0, f64::NAN, 15.0),
            (10.0, 2.0, f64::NAN),
            (10.0, 2.0, inf),
        ] {
            assert_eq!(first_excluded_step(bound, cost, cutoff, inf), None);
            assert_eq!(first_excluded_step(bound, cost, cutoff, 5.0), None);
        }
    }

    /// Over random operands of mixed magnitudes, the step returned reaches
    /// the cutoff as computed: no value is excluded that the rule keeps. And
    /// where the sum resolves a step, the step two before it does not: at
    /// most one value is kept that the rule excludes.
    #[test]
    fn the_step_holds_through_the_round_off_of_the_quotient() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut unit = move || (next() >> 11) as f64 / (1u64 << 53) as f64;
        let mut magnitude = |unit: &mut dyn FnMut() -> f64| 10f64.powi((unit() * 12.0) as i32 - 6);
        let (mut found, mut resolved) = (0, 0);
        for _ in 0..200_000 {
            let bound = (unit() - 0.5) * magnitude(&mut unit);
            let cost = unit().max(1e-9) * magnitude(&mut unit);
            // Every other case on a whole number of steps, where the
            // round-off decides.
            let cutoff = if unit() < 0.5 {
                bound + cost * (unit() * 20.0).ceil()
            } else {
                bound + unit() * magnitude(&mut unit)
            };
            let Some(step) = first_excluded_step(bound, cost, cutoff, 1e15) else {
                continue;
            };
            found += 1;
            assert!(step >= 1.0 && step.fract() == 0.0);
            assert!(bound + cost * step >= cutoff);
            if cost >= 1e-6 * bound.abs().max(cutoff.abs()) {
                resolved += 1;
                assert!(step < 3.0 || bound + cost * (step - 2.0) < cutoff);
            }
        }
        assert!(found > 100_000 && resolved > 50_000, "{found} {resolved}");
    }
}
