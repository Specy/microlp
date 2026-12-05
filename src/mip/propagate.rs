//! Node propagation: the bounds a node's rows imply under its bounds, read
//! before the node's LP is solved. An integer var's implied bound, rounded to
//! an integer, cuts points the rows alone keep, and a var it fixes leaves the
//! LP.
//!
//! The arithmetic is presolve's ([`Activity`], [`Implied`]), with its two
//! sets of bounds: those IN FORCE, which the LP sees, and the WORKING ones,
//! every valid implication, which only drive further deductions. Of what a
//! call deduces, an integer var's bounds are kept and put in force; a
//! continuous var's working bounds end with the call. They carry a deduction
//! from one integer var to another through a continuous one, and the LP
//! holds a continuous var to its rows without them.

use super::params::{PROPAGATION_MAX_WAVES, PROPAGATION_MIN_STEP};
use crate::presolve::{Activity, Implied, Tightening};
use crate::solver::{bound_tolerance, slack_tol, INFINITE_BOUND};
use crate::{ComparisonOp, CsVec, VarDomain};

/// The rows of a search and the scratch state of one propagation.
#[derive(Clone, Debug)]
pub(crate) struct Propagator {
    /// The terms `(var, coefficient)` of row `r`, zero coefficients left
    /// out, at `row_starts[r]..row_starts[r + 1]` of `terms`.
    row_starts: Vec<usize>,
    terms: Vec<(usize, f64)>,
    /// Per row, its sides `lo <= a·x <= hi`, infinite where it has none.
    sides: Vec<(f64, f64)>,
    /// The rows of var `v`, each with the var's coefficient in it, at
    /// `var_starts[v]..var_starts[v + 1]` of `var_rows`.
    var_starts: Vec<usize>,
    var_rows: Vec<(usize, f64)>,
    integer: Vec<bool>,
    /// The user's absolute feasibility tolerance.
    feasibility: f64,
    /// The bounds in force and the working bounds: the root's between
    /// calls, the node's during one.
    lo: Vec<f64>,
    hi: Vec<f64>,
    working_lo: Vec<f64>,
    working_hi: Vec<f64>,
    /// The vars whose bounds differ from the root's, to restore.
    touched: Vec<usize>,
    is_touched: Vec<bool>,
    /// The integer vars a call put a bound in force for.
    kept: Vec<usize>,
    is_kept: Vec<bool>,
    /// The rows to read next, and those of the wave being read.
    queue: Vec<usize>,
    queued: Vec<bool>,
    wave: Vec<usize>,
}

impl Propagator {
    /// A propagator over `rows`, the rows the engine holds, and the root's
    /// `bounds`.
    pub(crate) fn new(
        bounds: &[(f64, f64)],
        rows: &[(CsVec, ComparisonOp, f64)],
        domains: &[VarDomain],
        feasibility: f64,
    ) -> Self {
        let num_vars = bounds.len();
        let mut row_starts = vec![0];
        let mut terms = Vec::new();
        let mut sides = Vec::with_capacity(rows.len());
        let mut var_starts = vec![0; num_vars + 1];
        for (coeffs, op, rhs) in rows {
            for (var, &coeff) in coeffs.iter().filter(|&(_, &coeff)| coeff != 0.0) {
                terms.push((var, coeff));
                var_starts[var + 1] += 1;
            }
            row_starts.push(terms.len());
            sides.push(match op {
                ComparisonOp::Le => (f64::NEG_INFINITY, *rhs),
                ComparisonOp::Ge => (*rhs, f64::INFINITY),
                ComparisonOp::Eq => (*rhs, *rhs),
            });
        }
        for var in 0..num_vars {
            var_starts[var + 1] += var_starts[var];
        }
        let mut next = var_starts.clone();
        let mut var_rows = vec![(0, 0.0); terms.len()];
        for row in 0..sides.len() {
            for &(var, coeff) in &terms[row_starts[row]..row_starts[row + 1]] {
                var_rows[next[var]] = (row, coeff);
                next[var] += 1;
            }
        }
        let (lo, hi): (Vec<f64>, Vec<f64>) = bounds.iter().copied().unzip();
        Propagator {
            queued: vec![false; sides.len()],
            row_starts,
            terms,
            sides,
            var_starts,
            var_rows,
            integer: domains
                .iter()
                .map(|domain| matches!(domain, VarDomain::Integer | VarDomain::Boolean))
                .collect(),
            feasibility,
            working_lo: lo.clone(),
            working_hi: hi.clone(),
            lo,
            hi,
            touched: Vec::new(),
            is_touched: vec![false; num_vars],
            kept: Vec::new(),
            is_kept: vec![false; num_vars],
            queue: Vec::new(),
            wave: Vec::new(),
        }
    }

    /// The integer bounds the rows imply at a node, as `(var, lo, hi)`
    /// sorted by var.
    ///
    /// `bounds` are the node's, one entry per var whose bounds differ from
    /// the `root`'s, and `fresh` the vars whose bounds no call has read
    /// yet: only their rows are read, then those of each var a deduction
    /// moves ([`Self::queue_rows_of`]), in waves, [`PROPAGATION_MAX_WAVES`]
    /// at most.
    ///
    /// The reading stops at a row that leaves the node no point, with the
    /// bounds implied so far. That verdict is not returned: it carries no
    /// proof, and the node's LP, infeasible under those bounds, has the
    /// engine's.
    pub(crate) fn run(
        &mut self,
        root: &[(f64, f64)],
        bounds: &[(usize, f64, f64)],
        fresh: &[usize],
    ) -> Vec<(usize, f64, f64)> {
        for &(var, lo, hi) in bounds {
            self.touch(var);
            (self.lo[var], self.hi[var]) = (lo, hi);
            (self.working_lo[var], self.working_hi[var]) = (lo, hi);
        }
        for &var in fresh {
            // Which of its bounds is fresh is not known: each that differs
            // from the root's counts.
            let (lo, hi) = root[var];
            self.queue_rows_of(var, self.lo[var] > lo, self.hi[var] < hi);
        }
        let mut feasible = true;
        for _ in 0..PROPAGATION_MAX_WAVES {
            if !feasible || self.queue.is_empty() {
                break;
            }
            std::mem::swap(&mut self.wave, &mut self.queue);
            for at in 0..self.wave.len() {
                let row = self.wave[at];
                // Cleared before the row is read: a bound of its own that
                // it moves queues it again.
                self.queued[row] = false;
                feasible = feasible && self.read_row(row);
            }
            self.wave.clear();
        }
        for row in self.queue.drain(..) {
            self.queued[row] = false;
        }
        self.kept.sort_unstable();
        let mut implied = Vec::with_capacity(self.kept.len());
        for var in self.kept.drain(..) {
            self.is_kept[var] = false;
            implied.push((var, self.lo[var], self.hi[var]));
        }
        for var in self.touched.drain(..) {
            self.is_touched[var] = false;
            (self.lo[var], self.hi[var]) = root[var];
            (self.working_lo[var], self.working_hi[var]) = root[var];
        }
        implied
    }

    /// Read row `row` under the working bounds: tighten the bounds it
    /// implies. Whether it leaves the node a point.
    fn read_row(&mut self, row: usize) -> bool {
        let (start, end) = (self.row_starts[row], self.row_starts[row + 1]);
        let (row_lo, row_hi) = self.sides[row];
        let feasibility = self.feasibility;
        let activity = Activity::over(
            self.terms[start..end].iter().copied(),
            &self.working_lo,
            &self.working_hi,
            |var, upper| {
                bound_tolerance(feasibility, if upper { self.hi[var] } else { self.lo[var] })
            },
        );
        // The engine's budget for the row at a magnitude.
        let budget = |magnitude: f64| slack_tol(feasibility, magnitude, end - start);
        // The working box, widened by the bound slack, holds every point the
        // engine may return: a side its best corner misses by more than the
        // budget at that corner is a proof.
        if row_hi.is_finite()
            && activity.ninf_l == 0
            && activity.l - activity.slack_l > row_hi + budget(activity.abs_l + row_hi.abs())
        {
            return false;
        }
        if row_lo.is_finite()
            && activity.ninf_u == 0
            && activity.u + activity.slack_u < row_lo - budget(activity.abs_u + row_lo.abs())
        {
            return false;
        }
        // A side implies a bound tighter than a var's own only where the
        // var's term ranges wider than the room the side leaves the corner it
        // is read against, or where that corner lacks one bound: the bound
        // of the term that lacks it.
        let binds = |side: f64, unbounded: u32, room: f64| {
            side.is_finite()
                && match unbounded {
                    0 => activity.widest > room,
                    1 => true,
                    _ => false,
                }
        };
        let binds_above = binds(row_hi, activity.ninf_l, row_hi - activity.l);
        let binds_below = binds(row_lo, activity.ninf_u, activity.u - row_lo);
        for at in start..end {
            let (var, coeff) = self.terms[at];
            // Read once for both sides: the activity was taken over these.
            let (lo, hi) = (self.working_lo[var], self.working_hi[var]);
            for (side, upper_side, binds) in
                [(row_hi, true, binds_above), (row_lo, false, binds_below)]
            {
                if !binds {
                    continue;
                }
                let implied =
                    activity.implied(coeff, lo, hi, side, upper_side, side.abs(), 0.0, budget);
                if implied.is_some_and(|implied| !self.tighten(var, &implied)) {
                    return false;
                }
            }
        }
        true
    }

    /// Take the bound `implied` on `var`: into the working bounds, and for
    /// an integer var into the bounds in force where it moves the bound by
    /// [`PROPAGATION_MIN_STEP`] of the var's range at least, and not to a
    /// magnitude that counts as infinite ([`INFINITE_BOUND`]). `false` where
    /// it leaves the var no value.
    fn tighten(&mut self, var: usize, implied: &Implied) -> bool {
        let (lo, hi) = (self.lo[var], self.hi[var]);
        let working = (self.working_lo[var], self.working_hi[var]);
        let opposite = if implied.upper { lo } else { hi };
        let opposite_tol = bound_tolerance(self.feasibility, opposite);
        let bound = match implied.tightening(self.integer[var], (lo, hi), working, opposite_tol) {
            Tightening::None => return true,
            Tightening::Empty => return false,
            Tightening::To(bound) => bound,
        };
        let step = if implied.upper {
            hi - bound
        } else {
            bound - lo
        };
        let keep = self.integer[var]
            && step >= PROPAGATION_MIN_STEP * (hi - lo)
            && bound.abs() < INFINITE_BOUND;
        let tightens = if implied.upper {
            bound < working.1
        } else {
            bound > working.0
        };
        if !(keep || tightens) {
            return true;
        }
        self.touch(var);
        if implied.upper {
            self.working_hi[var] = working.1.min(bound);
        } else {
            self.working_lo[var] = working.0.max(bound);
        }
        if keep {
            if implied.upper {
                self.hi[var] = bound;
            } else {
                self.lo[var] = bound;
            }
            if !self.is_kept[var] {
                self.is_kept[var] = true;
                self.kept.push(var);
            }
        }
        self.queue_rows_of(var, !implied.upper, implied.upper);
        true
    }

    fn touch(&mut self, var: usize) {
        if !self.is_touched[var] {
            self.is_touched[var] = true;
            self.touched.push(var);
        }
    }

    /// Queue the rows of `var` that can imply more now that its lower bound
    /// rose (`lower`) or its upper bound fell (`upper`): a side of a row
    /// reads the corner where the activity is furthest from it, which a bound
    /// moves only where its var sits at that bound there.
    fn queue_rows_of(&mut self, var: usize, lower: bool, upper: bool) {
        for &(row, coeff) in &self.var_rows[self.var_starts[var]..self.var_starts[var + 1]] {
            let (row_lo, row_hi) = self.sides[row];
            // The least activity has the var at its lower bound under a
            // positive coefficient, the most at its upper bound.
            let raises_least = if coeff > 0.0 { lower } else { upper };
            let lowers_most = if coeff > 0.0 { upper } else { lower };
            let reads = (raises_least && row_hi.is_finite()) || (lowers_most && row_lo.is_finite());
            if reads && !self.queued[row] {
                self.queued[row] = true;
                self.queue.push(row);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const INF: f64 = f64::INFINITY;

    type Row<'a> = (&'a [(usize, f64)], ComparisonOp, f64);

    /// A propagator over `rows` and the root `bounds`, where `integer` says
    /// which vars are integer.
    fn propagator(bounds: &[(f64, f64)], integer: &[bool], rows: &[Row]) -> Propagator {
        let n = bounds.len();
        let rows: Vec<_> = rows
            .iter()
            .map(|&(terms, op, rhs)| {
                let coeffs = CsVec::new_from_unsorted(
                    n,
                    terms.iter().map(|term| term.0).collect(),
                    terms.iter().map(|term| term.1).collect(),
                )
                .unwrap();
                (coeffs, op, rhs)
            })
            .collect();
        let domains: Vec<_> = integer
            .iter()
            .map(|&integer| {
                if integer {
                    VarDomain::Integer
                } else {
                    VarDomain::Real
                }
            })
            .collect();
        Propagator::new(bounds, &rows, &domains, 1e-7)
    }

    const KNAPSACK: Row = (
        &[(0, 5.0), (1, 7.0), (2, 4.0), (3, 3.0)],
        ComparisonOp::Le,
        14.0,
    );

    #[test]
    fn a_knapsack_row_fixes_the_items_that_no_longer_fit() {
        let root = [(0.0, 1.0); 4];
        let mut p = propagator(&root, &[true; 4], &[KNAPSACK]);
        // With the first two items in, 2 of the 14 are left.
        let node = [(0, 1.0, 1.0), (1, 1.0, 1.0)];
        assert_eq!(
            p.run(&root, &node, &[1]),
            vec![(2, 0.0, 0.0), (3, 0.0, 0.0)]
        );
        // With one in, every other item still fits.
        assert_eq!(p.run(&root, &[(1, 1.0, 1.0)], &[1]), vec![]);
    }

    #[test]
    fn a_deduction_passes_through_a_continuous_var_whose_bound_is_not_returned() {
        // c <= 10 b and k <= c: with b at 0, c is at most 0, and so is k.
        let root = [(0.0, 1.0), (0.0, 10.0), (0.0, 5.0)];
        let rows: [Row; 2] = [
            (&[(1, 1.0), (0, -10.0)], ComparisonOp::Le, 0.0),
            (&[(2, 1.0), (1, -1.0)], ComparisonOp::Le, 0.0),
        ];
        let mut p = propagator(&root, &[true, false, true], &rows);
        assert_eq!(p.run(&root, &[(0, 0.0, 0.0)], &[0]), vec![(2, 0.0, 0.0)]);
    }

    #[test]
    fn a_row_no_point_can_meet_implies_nothing() {
        let root = [(0.0, 1.0); 2];
        // x + y >= 2 with x at 0.
        let rows: [Row; 1] = [(&[(0, 1.0), (1, 1.0)], ComparisonOp::Ge, 2.0)];
        let mut p = propagator(&root, &[true; 2], &rows);
        assert_eq!(p.run(&root, &[(0, 0.0, 0.0)], &[0]), vec![]);
        // x + y >= 1 with x at 0 leaves y at 1.
        let rows: [Row; 1] = [(&[(0, 1.0), (1, 1.0)], ComparisonOp::Ge, 1.0)];
        let mut p = propagator(&root, &[true; 2], &rows);
        assert_eq!(p.run(&root, &[(0, 0.0, 0.0)], &[0]), vec![(1, 1.0, 1.0)]);
    }

    #[test]
    fn a_bound_that_moves_away_from_a_side_queues_no_row() {
        let root = [(0.0, 1.0); 4];
        let mut p = propagator(&root, &[true; 4], &[KNAPSACK]);
        // With the first two items in, the last no longer fits. An item
        // taken out does not make that so: its row is not read for it.
        let node = [(0, 1.0, 1.0), (1, 1.0, 1.0), (2, 0.0, 0.0)];
        assert_eq!(p.run(&root, &node, &[2]), vec![]);
        assert_eq!(p.run(&root, &node, &[1]), vec![(3, 0.0, 0.0)]);
    }

    #[test]
    fn the_reading_stops_where_an_integer_var_is_left_no_value() {
        // 2x + 2b = 3 with b at 0 holds at x = 1.5 only: at most 1, and
        // then at least 2. The first bound stands, and under it the LP has
        // no point.
        let root = [(0.0, 3.0), (0.0, 1.0)];
        let b_at_0 = [(1, 0.0, 0.0)];
        let rows: [Row; 1] = [(&[(0, 2.0), (1, 2.0)], ComparisonOp::Eq, 3.0)];
        let mut p = propagator(&root, &[true; 2], &rows);
        assert_eq!(p.run(&root, &b_at_0, &[1]), vec![(0, 0.0, 1.0)]);
        // A continuous var takes the value, and its bounds are not returned.
        let mut p = propagator(&root, &[false, true], &rows);
        assert_eq!(p.run(&root, &b_at_0, &[1]), vec![]);
    }

    #[test]
    fn a_call_leaves_the_root_bounds_for_the_next() {
        let root = [(0.0, 1.0); 4];
        let mut p = propagator(&root, &[true; 4], &[KNAPSACK]);
        let node = [(0, 1.0, 1.0), (1, 1.0, 1.0)];
        let first = p.run(&root, &node, &[1]);
        assert_eq!(p.run(&root, &node, &[1]), first);
        // Nor does one that stops at a row no point can meet: 5 + 7 + 4 > 14.
        let full = [(0, 1.0, 1.0), (1, 1.0, 1.0), (2, 1.0, 1.0)];
        assert_eq!(p.run(&root, &full, &[2]), vec![]);
        assert_eq!(p.run(&root, &node, &[1]), first);
        // At the root nothing is implied.
        assert_eq!(p.run(&root, &[], &[0, 1, 2, 3]), vec![]);
    }

    #[test]
    fn a_small_step_on_a_wide_range_is_not_put_in_force() {
        // x >= 2 b.
        let step_of_2: Row = (&[(0, 1.0), (1, -2.0)], ComparisonOp::Ge, 0.0);
        let b_at_1 = [(1, 1.0, 1.0)];
        // On a range of a thousand a step of 2 counts.
        let root = [(0.0, 1000.0), (0.0, 1.0)];
        let mut p = propagator(&root, &[true; 2], &[step_of_2]);
        assert_eq!(p.run(&root, &b_at_1, &[1]), vec![(0, 2.0, 1000.0)]);
        // On a range of 1e9 it does not.
        let root = [(0.0, 1e9), (0.0, 1.0)];
        let mut p = propagator(&root, &[true; 2], &[step_of_2]);
        assert_eq!(p.run(&root, &b_at_1, &[1]), vec![]);
        // A step of half that range counts: x >= y, with y at least 5e8.
        let root = [(0.0, 1e9), (0.0, 1e9)];
        let above: Row = (&[(0, 1.0), (1, -1.0)], ComparisonOp::Ge, 0.0);
        let mut p = propagator(&root, &[true; 2], &[above]);
        assert_eq!(p.run(&root, &[(1, 5e8, 1e9)], &[1]), vec![(0, 5e8, 1e9)]);
    }

    #[test]
    fn a_bound_too_small_to_put_in_force_still_implies_others() {
        // x >= 2 b and k >= x: on a range of 3000 a step of 2 on x is not
        // put in force, and k, 12 above its lower bound, is at least 2.
        let rows: [Row; 2] = [
            (&[(0, 1.0), (1, -2.0)], ComparisonOp::Ge, 0.0),
            (&[(2, 1.0), (0, -1.0)], ComparisonOp::Ge, 0.0),
        ];
        let root = [(0.0, 3000.0), (0.0, 1.0), (-10.0, 3000.0)];
        let mut p = propagator(&root, &[true; 3], &rows);
        assert_eq!(p.run(&root, &[(1, 1.0, 1.0)], &[1]), vec![(2, 2.0, 3000.0)]);
    }

    #[test]
    fn no_bound_is_put_in_force_at_a_magnitude_that_counts_as_infinite() {
        // x >= c b for a free integer x, with b at 1.
        let root = [(-INF, INF), (0.0, 1.0)];
        let b_at_1 = [(1, 1.0, 1.0)];
        let rows: [Row; 1] = [(&[(0, 1.0), (1, -1e6)], ComparisonOp::Ge, 0.0)];
        let mut p = propagator(&root, &[true; 2], &rows);
        assert_eq!(p.run(&root, &b_at_1, &[1]), vec![(0, 1e6, INF)]);
        let rows: [Row; 1] = [(&[(0, 1.0), (1, -1e300)], ComparisonOp::Ge, 0.0)];
        let mut p = propagator(&root, &[true; 2], &rows);
        assert_eq!(p.run(&root, &b_at_1, &[1]), vec![]);
    }

    #[test]
    fn a_bound_queues_the_rows_whose_corner_it_moves() {
        let root = [(0.0, 5.0); 2];
        // y - x >= 0: the lower bound of x, under its negative coefficient,
        // lowers the most the row can be, which its lower side reads. The
        // upper bound of x moves the corner of a side the row lacks.
        let rows: [Row; 1] = [(&[(1, 1.0), (0, -1.0)], ComparisonOp::Ge, 0.0)];
        let mut p = propagator(&root, &[true; 2], &rows);
        assert_eq!(p.run(&root, &[(0, 3.0, 5.0)], &[0]), vec![(1, 3.0, 5.0)]);
        assert_eq!(p.run(&root, &[(0, 0.0, 2.0)], &[0]), vec![]);
        // y - x = 0 has both sides.
        let rows: [Row; 1] = [(&[(1, 1.0), (0, -1.0)], ComparisonOp::Eq, 0.0)];
        let mut p = propagator(&root, &[true; 2], &rows);
        assert_eq!(p.run(&root, &[(0, 3.0, 5.0)], &[0]), vec![(1, 3.0, 5.0)]);
        assert_eq!(p.run(&root, &[(0, 0.0, 2.0)], &[0]), vec![(1, 0.0, 2.0)]);
    }

    #[test]
    fn a_side_missed_within_its_tolerance_is_still_read() {
        // x + y <= 1 - 1e-8 with x at 1: the least the row can be misses
        // the side by less than its tolerance, and y is at most 0.
        let root = [(0.0, 1.0); 2];
        let rows: [Row; 1] = [(&[(0, 1.0), (1, 1.0)], ComparisonOp::Le, 1.0 - 1e-8)];
        let mut p = propagator(&root, &[true; 2], &rows);
        assert_eq!(p.run(&root, &[(0, 1.0, 1.0)], &[0]), vec![(1, 0.0, 0.0)]);
    }

    #[test]
    fn only_the_rows_of_fresh_vars_are_read() {
        let root = [(0.0, 1.0); 4];
        let rows: [Row; 2] = [
            (&[(0, 1.0), (1, 1.0)], ComparisonOp::Le, 1.0),
            (&[(2, 1.0), (3, 1.0)], ComparisonOp::Le, 1.0),
        ];
        let mut p = propagator(&root, &[true; 4], &rows);
        let node = [(0, 1.0, 1.0), (2, 1.0, 1.0)];
        assert_eq!(p.run(&root, &node, &[0]), vec![(1, 0.0, 0.0)]);
        assert_eq!(
            p.run(&root, &node, &[0, 2]),
            vec![(1, 0.0, 0.0), (3, 0.0, 0.0)]
        );
    }

    #[test]
    fn a_row_bounds_the_one_var_it_has_no_bound_for() {
        // x + y + z <= 10 with y free and z at least 1: the others at their
        // least leave y at most 9, and nothing bounds them while y is free
        // below.
        let rows: [Row; 1] = [(&[(0, 1.0), (1, 1.0), (2, 1.0)], ComparisonOp::Le, 10.0)];
        let z_from_1 = [(2, 1.0, 5.0)];
        let root = [(0.0, INF), (-INF, INF), (0.0, 5.0)];
        let mut p = propagator(&root, &[true; 3], &rows);
        assert_eq!(p.run(&root, &z_from_1, &[2]), vec![(1, -INF, 9.0)]);
        // Two free vars: no bound for either.
        let root = [(-INF, INF), (-INF, INF), (0.0, 5.0)];
        let mut p = propagator(&root, &[true; 3], &rows);
        assert_eq!(p.run(&root, &z_from_1, &[2]), vec![]);
    }

    #[test]
    fn a_row_implies_nothing_within_the_room_of_a_huge_term() {
        // 10 b + x <= 13.3 with b at 1 leaves x at most 3.
        let root = [(0.0, 1.0), (0.0, 10.0)];
        let b_at_1 = [(0, 1.0, 1.0)];
        let rows: [Row; 1] = [(&[(0, 10.0), (1, 1.0)], ComparisonOp::Le, 13.3)];
        let mut p = propagator(&root, &[true; 2], &rows);
        assert_eq!(p.run(&root, &b_at_1, &[0]), vec![(1, 0.0, 3.0)]);
        // Under 1e12 the tolerance on b alone moves the row by more than
        // the whole range of x.
        let rows: [Row; 1] = [(&[(0, 1e12), (1, 1.0)], ComparisonOp::Le, 1e12 + 3.3)];
        let mut p = propagator(&root, &[true; 2], &rows);
        assert_eq!(p.run(&root, &b_at_1, &[0]), vec![]);
    }
}
