//! Special ordered sets: when a set holds, and how a violated one is split.
//!
//! A [`SosSet`] is a list of structural vars ordered by weight. SOS1 allows at
//! most one member to be nonzero; SOS2 allows at most two, and they must be
//! adjacent in the weight order. Members may be continuous or integer. Sets
//! never reach the engine: the search enforces them by branching, as it does
//! integrality.
//!
//! # When a member counts as zero
//!
//! A member counts as zero when its value meets the bound `[0, 0]` within the
//! contract every bound is held to (`crate::solver::outside_bounds` at
//! [`crate::Tolerances::feasibility`]), or when its bounds in force are
//! `[0, 0]`. Values are reported as the engine computed them, as an integer
//! var's are within `int_tol` of its integer: nothing is snapped, since a
//! snapped value would no longer be the point the rows were verified at.
//!
//! The second rule makes the search terminate whatever the tolerances: a
//! member its bounds hold at zero is never counted again, so each child of a
//! violated set fixes at least one member still free, and the number of free
//! members strictly decreases down any path of the tree.
//!
//! # Branching (Beale–Tomlin)
//!
//! Let the counted nonzero members sit at positions `a..=b` (`a < b`, since a
//! satisfied set never reaches the split). The weighted mean of their weights
//! picks a split position `r` (or the span midpoint `a + (b - a) / 2` for an
//! SOS1 whose weights across `a..=b` are all equal):
//!
//! * SOS1: `a <= r < b`; the left child zeroes positions `> r`, the right
//!   child zeroes positions `<= r`.
//! * SOS2: `a < r < b`; the left child zeroes positions `> r`, the right child
//!   zeroes positions `< r`, and position `r` stays free in both.
//!
//! Either way the left child zeroes position `b` and the right child position
//! `a`, so both children exclude the current point.
//!
//! Of the violated sets, the search splits the one with the most mass outside
//! the heaviest group of members the set allows nonzero together (one member
//! for SOS1, two adjacent ones for SOS2; [`SosSet::violation_of_nz`]), the first in
//! declaration order on a tie. Splitting the first violated set instead makes
//! the tree grow quickly with the number of sets: on six interconnector loss
//! curves of 60 to 120 breakpoints (`crate::tests::sos_losses`, seeds 0 to
//! 23), the first violated set took 81,395 nodes, one seed stopping at a
//! 50,000-node limit, and the most violated set took 738, every seed at the
//! same optimum. The split position stays at the weighted mean: the midpoint
//! of the span `a..=b` took 1,972 nodes with the most violated set.
//!
//! Adapted from Adel Kaleche's SOS branching (Specy/microlp#50).

use crate::solver::{outside_bounds, Solver};

/// Which special-ordered-set rule a set enforces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SosKind {
    /// At most one nonzero member.
    Sos1,
    /// At most two nonzero members, adjacent in weight order.
    Sos2,
}

impl SosKind {
    /// The fewest members a set of this kind needs to constrain anything.
    pub(crate) fn min_members(self) -> usize {
        match self {
            SosKind::Sos1 => 2,
            SosKind::Sos2 => 3,
        }
    }
}

/// One special ordered set: members sorted by ascending weight.
#[derive(Clone, Debug)]
pub(crate) struct SosSet {
    pub kind: SosKind,
    /// Structural var indices, in ascending weight order.
    pub members: Vec<usize>,
    /// The members' weights, in the same order.
    pub weights: Vec<f64>,
}

/// A branching decision on one set: which members each child fixes to zero.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Split {
    /// Members the left child fixes to zero (positions above the split).
    pub left_zero: Vec<usize>,
    /// Members the right child fixes to zero (positions below the split).
    pub right_zero: Vec<usize>,
    /// Sum of `|x|` over the counted nonzero members the left child keeps
    /// free, which decides the child the search dives into first. For SOS2
    /// the split position stays free in both children and counts on both
    /// sides.
    pub left_mass: f64,
    /// Same for the right child.
    pub right_mass: f64,
}

/// How a point's members are read: each one's value, and whether its bounds
/// in force are `[0, 0]`.
pub(crate) struct Point<'a> {
    pub value: &'a dyn Fn(usize) -> f64,
    pub fixed_to_zero: &'a dyn Fn(usize) -> bool,
    /// A member whose value meets `[0, 0]` within this absolute tolerance
    /// counts as zero; `None` counts every nonzero value (the strict test of
    /// a candidate the guard rejected).
    pub zero_tol: Option<f64>,
}

impl Point<'_> {
    /// `|x|` of member `v` if it counts as nonzero, else `None`.
    fn nonzero(&self, v: usize) -> Option<f64> {
        if (self.fixed_to_zero)(v) {
            return None;
        }
        let x = (self.value)(v);
        let counts = match self.zero_tol {
            Some(tol) => outside_bounds(x, 0.0, 0.0, tol),
            None => x != 0.0,
        };
        counts.then_some(x.abs())
    }
}

impl SosSet {
    /// The counted nonzero members as `(position, |x|)`.
    fn nonzero_positions(&self, point: &Point) -> Vec<(usize, f64)> {
        self.members
            .iter()
            .enumerate()
            .filter_map(|(pos, &v)| point.nonzero(v).map(|m| (pos, m)))
            .collect()
    }

    fn is_violated_nz(&self, nz: &[(usize, f64)]) -> bool {
        match self.kind {
            SosKind::Sos1 => nz.len() >= 2,
            SosKind::Sos2 => match (nz.first(), nz.last()) {
                (Some(&(a, _)), Some(&(b, _))) => b - a >= 2,
                _ => false,
            },
        }
    }

    /// Mass outside the heaviest allowed group, computed directly from the
    /// counted nonzero positions `nz` by summing the remaining entries so a
    /// large member cannot cancel out a small violating one.
    fn violation_of_nz(&self, nz: &[(usize, f64)]) -> f64 {
        if !self.is_violated_nz(nz) {
            return 0.0;
        }
        let mut best_range = 0..=0;
        let mut best_kept = -1.0_f64;
        for k in 0..nz.len() {
            let (end, kept) = match self.kind {
                SosKind::Sos1 => (k, nz[k].1),
                SosKind::Sos2 => {
                    if k + 1 < nz.len() && nz[k + 1].0 == nz[k].0 + 1 {
                        (k + 1, nz[k].1 + nz[k + 1].1)
                    } else {
                        (k, nz[k].1)
                    }
                }
            };
            if kept > best_kept {
                best_kept = kept;
                best_range = k..=end;
            }
        }
        nz.iter()
            .enumerate()
            .filter(|(i, _)| !best_range.contains(i))
            .map(|(_, &(_, m))| m)
            .sum()
    }

    /// The mass (`Σ |x|` over the counted nonzero members) outside the
    /// heaviest group of members the set allows nonzero together: one member
    /// for SOS1, two adjacent ones for SOS2. Zero when the set holds.
    #[cfg(test)]
    pub(crate) fn violation(&self, point: &Point) -> f64 {
        self.violation_of_nz(&self.nonzero_positions(point))
    }

    /// Whether the set holds at `point`.
    pub(crate) fn is_satisfied(&self, point: &Point) -> bool {
        let mut first: Option<usize> = None;
        for (pos, &v) in self.members.iter().enumerate() {
            if point.nonzero(v).is_some() {
                match first {
                    None => first = Some(pos),
                    Some(a) => match self.kind {
                        SosKind::Sos1 => return false,
                        SosKind::Sos2 if pos - a >= 2 => return false,
                        SosKind::Sos2 => {}
                    },
                }
            }
        }
        true
    }

    /// The branching split of a set violated at `point`, or `None` when it
    /// holds there.
    #[cfg(test)]
    pub(crate) fn split(&self, point: &Point) -> Option<Split> {
        let nz = self.nonzero_positions(point);
        self.is_violated_nz(&nz).then(|| self.split_nz(&nz, point))
    }

    /// Split a set already known to be violated at `nz`.
    fn split_nz(&self, nz: &[(usize, f64)], point: &Point) -> Split {
        let a = nz[0].0;
        let b = nz[nz.len() - 1].0;

        // Weighted mean of the nonzero members' weights, then the last
        // position (zero members between `a` and `b` included) whose weight
        // does not exceed it. For an SOS1 whose weights across `a..=b` are
        // all equal, bisect the span instead of peeling off one member at a
        // time.
        let r = if self.kind == SosKind::Sos1 && self.weights[a] == self.weights[b] {
            a + (b - a) / 2
        } else {
            let mass: f64 = nz.iter().map(|&(_, m)| m).sum();
            let mean = nz.iter().map(|&(p, m)| self.weights[p] * m).sum::<f64>() / mass;
            (a..=b)
                .rev()
                .find(|&p| self.weights[p] <= mean)
                .unwrap_or(a)
        };
        let r = match self.kind {
            SosKind::Sos1 => r.clamp(a, b - 1),
            SosKind::Sos2 => r.clamp(a + 1, b - 1),
        };

        // Children carry only members that are still free: one already at
        // [0, 0] needs no new bound change.
        let free = |slice: &[usize]| -> Vec<usize> {
            slice
                .iter()
                .copied()
                .filter(|&v| !(point.fixed_to_zero)(v))
                .collect()
        };
        let (left_zero, right_zero) = match self.kind {
            SosKind::Sos1 => (free(&self.members[r + 1..]), free(&self.members[..=r])),
            SosKind::Sos2 => (free(&self.members[r + 1..]), free(&self.members[..r])),
        };
        let left_mass: f64 = nz.iter().filter(|&&(p, _)| p <= r).map(|&(_, m)| m).sum();
        let right_mass: f64 = nz
            .iter()
            .filter(|&&(p, _)| match self.kind {
                SosKind::Sos1 => p > r,
                SosKind::Sos2 => p >= r,
            })
            .map(|&(_, m)| m)
            .sum();
        Split {
            left_zero,
            right_zero,
            left_mass,
            right_mass,
        }
    }
}

/// Whether every set holds at `point`.
pub(crate) fn all_satisfied(sets: &[SosSet], point: &Point) -> bool {
    sets.iter().all(|s| s.is_satisfied(point))
}

/// The split of the set most violated at `point` (`SosSet::violation_of_nz`),
/// the first in declaration order on a tie, or `None` when every set holds.
pub(crate) fn most_violated(sets: &[SosSet], point: &Point) -> Option<Split> {
    let mut best_violation = -1.0_f64;
    let mut best: Option<(&SosSet, Vec<(usize, f64)>)> = None;
    for set in sets {
        let nz = set.nonzero_positions(point);
        if !set.is_violated_nz(&nz) {
            continue;
        }
        let violation = set.violation_of_nz(&nz);
        if best.is_none() || violation > best_violation {
            best_violation = violation;
            best = Some((set, nz));
        }
    }
    best.map(|(set, nz)| set.split_nz(&nz, point))
}

/// Whether `sets` hold at `values` (user units), a member counting as zero
/// within `zero_tol` (the bound contract at `[0, 0]`): the guard's check of
/// a reported point (`super::search::try_adopt_incumbent`,
/// `super::incumbent_feasible`), reading the values directly without
/// consulting node bounds.
pub(crate) fn values_satisfy(sets: &[SosSet], values: &[f64], zero_tol: f64) -> bool {
    all_satisfied(
        sets,
        &Point {
            value: &|v| values[v],
            fixed_to_zero: &|_| false,
            zero_tol: Some(zero_tol),
        },
    )
}

/// The solver's current point, a member counting as zero within `zero_tol`
/// (strictly, for `None`), and its split of the most violated set.
pub(crate) fn solver_split(
    sets: &[SosSet],
    solver: &Solver,
    zero_tol: Option<f64>,
) -> Option<Split> {
    most_violated(
        sets,
        &Point {
            value: &|v| solver.get_value(v),
            fixed_to_zero: &|v| solver.get_var_bounds(v) == (0.0, 0.0),
            zero_tol,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set(kind: SosKind, n: usize) -> SosSet {
        SosSet {
            kind,
            members: (10..10 + n).collect(),
            weights: (0..n).map(|i| i as f64 + 1.0).collect(),
        }
    }

    /// `x` as a point (members 10 up), nothing fixed, the strict test.
    fn satisfied(s: &SosSet, x: &[f64], fixed: &dyn Fn(usize) -> bool) -> bool {
        s.is_satisfied(&Point {
            value: &|v| x[v - 10],
            fixed_to_zero: fixed,
            zero_tol: None,
        })
    }

    fn split(s: &SosSet, x: &[f64], fixed: &dyn Fn(usize) -> bool) -> Option<Split> {
        s.split(&Point {
            value: &|v| x[v - 10],
            fixed_to_zero: fixed,
            zero_tol: None,
        })
    }

    fn none_fixed(_: usize) -> bool {
        false
    }

    /// An SOS2 over members `first..first + x.len()`, weights 1 up.
    fn sos2_at(first: usize, n: usize) -> SosSet {
        SosSet {
            kind: SosKind::Sos2,
            members: (first..first + n).collect(),
            weights: (0..n).map(|i| i as f64 + 1.0).collect(),
        }
    }

    #[test]
    fn the_most_violated_set_is_split_first_on_a_tie() {
        // Set A (members 10..15) has half its mass outside its best adjacent
        // pair, set B (20..25) a tenth, set C (30..35) holds.
        let mut x = vec![0.0; 40];
        x[10] = 0.5;
        x[14] = 0.5;
        x[20] = 0.9;
        x[24] = 0.1;
        x[31] = 0.4;
        x[32] = 0.6;
        let point = Point {
            value: &|v| x[v],
            fixed_to_zero: &none_fixed,
            zero_tol: Some(1e-9),
        };
        let (a, b, c) = (sos2_at(10, 5), sos2_at(20, 5), sos2_at(30, 5));
        assert_eq!(a.violation(&point), 0.5);
        assert!((b.violation(&point) - 0.1).abs() < 1e-15);
        assert_eq!(c.violation(&point), 0.0);
        let sets = [c.clone(), b.clone(), a.clone()];
        assert_eq!(most_violated(&sets, &point), a.split(&point));
        // A tie goes to the set declared first.
        let a2 = sos2_at(10, 5);
        let mut y = x.clone();
        y[20] = 0.5;
        y[24] = 0.5;
        let tie = Point {
            value: &|v| y[v],
            fixed_to_zero: &none_fixed,
            zero_tol: Some(1e-9),
        };
        assert_eq!(most_violated(&[b.clone(), a2.clone()], &tie), b.split(&tie));
        assert_eq!(most_violated(&[a2.clone(), b], &tie), a2.split(&tie));
        assert_eq!(most_violated(&[c], &point), None);
    }

    #[test]
    fn sos1_violation_is_the_mass_off_its_heaviest_member() {
        let s = set(SosKind::Sos1, 4);
        let x = [1.0, 0.0, -3.0, 0.5];
        let point = Point {
            value: &|v| x[v - 10],
            fixed_to_zero: &none_fixed,
            zero_tol: None,
        };
        assert_eq!(s.violation(&point), 1.5);
    }

    #[test]
    fn sos1_feasibility() {
        let s = set(SosKind::Sos1, 4);
        assert!(satisfied(&s, &[0.0, 0.0, 0.0, 0.0], &none_fixed));
        assert!(satisfied(&s, &[0.0, 3.0, 0.0, 0.0], &none_fixed));
        assert!(!satisfied(&s, &[1.0, 0.0, 0.0, -2.0], &none_fixed));
        // A member fixed to [0, 0] is zero whatever its value says.
        assert!(satisfied(&s, &[1e-12, 0.0, 0.0, -2.0], &|v| v == 10));
    }

    #[test]
    fn sos2_feasibility() {
        let s = set(SosKind::Sos2, 5);
        assert!(satisfied(&s, &[0.0; 5], &none_fixed));
        assert!(satisfied(&s, &[0.0, 0.0, 0.5, 0.0, 0.0], &none_fixed));
        assert!(satisfied(&s, &[0.0, 0.3, 0.7, 0.0, 0.0], &none_fixed));
        assert!(satisfied(&s, &[0.0, 0.0, 0.0, 0.7, 0.3], &none_fixed));
        // Two non-adjacent, or three consecutive: violated.
        assert!(!satisfied(&s, &[0.5, 0.0, 0.5, 0.0, 0.0], &none_fixed));
        assert!(!satisfied(&s, &[0.0, 0.2, 0.3, 0.5, 0.0], &none_fixed));
    }

    /// A member counts as zero within the bound contract at `[0, 0]`: the
    /// absolute tolerance, not a share of the member's range.
    #[test]
    fn a_member_within_the_bound_tolerance_of_zero_counts_as_zero() {
        let s = set(SosKind::Sos1, 3);
        let x = [5e-8, 2.0, 0.0];
        let value = |v: usize| x[v - 10];
        let point = |zero_tol| Point {
            value: &value,
            fixed_to_zero: &none_fixed,
            zero_tol,
        };
        assert!(s.is_satisfied(&point(Some(1e-7))));
        assert!(!s.is_satisfied(&point(Some(1e-8))));
        assert!(!s.is_satisfied(&point(None)));
    }

    /// For every nonzero pattern of a small set, both children must exclude
    /// the current point: the left child zeroes the last nonzero, the right
    /// child zeroes the first.
    #[test]
    fn split_children_exclude_the_point() {
        for kind in [SosKind::Sos1, SosKind::Sos2] {
            let n = 6;
            let s = set(kind, n);
            for pattern in 1u32..(1 << n) {
                let x: Vec<f64> = (0..n)
                    .map(|i| {
                        if pattern & (1 << i) != 0 {
                            0.5 + i as f64
                        } else {
                            0.0
                        }
                    })
                    .collect();
                let split = split(&s, &x, &none_fixed);
                assert_eq!(
                    split.is_none(),
                    satisfied(&s, &x, &none_fixed),
                    "{kind:?} {x:?}"
                );
                let Some(split) = split else { continue };
                let nz: Vec<usize> = (0..n).filter(|&i| x[i] != 0.0).collect();
                let first = 10 + nz[0];
                let last = 10 + nz[nz.len() - 1];
                assert!(split.left_zero.contains(&last), "{kind:?} {x:?} {split:?}");
                assert!(
                    split.right_zero.contains(&first),
                    "{kind:?} {x:?} {split:?}"
                );
                assert!(!split.left_zero.contains(&first));
                assert!(!split.right_zero.contains(&last));
                assert!(split.left_mass > 0.0 && split.right_mass > 0.0);
                // The two zero sets share no member (SOS2 keeps r free in both).
                assert!(split
                    .left_zero
                    .iter()
                    .all(|v| !split.right_zero.contains(v)));
                // Weight order is preserved within each side (ascending var
                // indices here because `set` numbers members in weight order).
                assert!(split.left_zero.windows(2).all(|w| w[0] < w[1]));
                assert!(split.right_zero.windows(2).all(|w| w[0] < w[1]));
            }
        }
    }

    #[test]
    fn sos2_split_keeps_position_r_free_in_both_children() {
        let s = set(SosKind::Sos2, 5);
        // Nonzeros at 0 and 4, equal mass: mean weight 3 → r = position 2.
        let split = split(&s, &[1.0, 0.0, 0.0, 0.0, 1.0], &none_fixed).unwrap();
        assert_eq!(split.left_zero, vec![13, 14]);
        assert_eq!(split.right_zero, vec![10, 11]);
    }

    #[test]
    fn sos1_split_uses_weighted_mean() {
        let s = set(SosKind::Sos1, 4);
        // Mass concentrated on the last member pulls the split up: mean
        // weight (1·1 + 4·9)/10 = 3.7 → r = position 2 (weight 3).
        let split = split(&s, &[1.0, 0.0, 0.0, 9.0], &none_fixed).unwrap();
        assert_eq!(split.left_zero, vec![13]);
        assert_eq!(split.right_zero, vec![10, 11, 12]);
    }

    #[test]
    fn violated_set_always_has_a_split_and_every_child_fixes_a_free_member() {
        // Members 10 and 11 already fixed to zero but carrying noise: only 12
        // and 13 count, so the split must fix one of THEM on each side and
        // omit already-fixed members.
        let s = set(SosKind::Sos1, 4);
        let fixed = |v: usize| v == 10 || v == 11;
        let split = split(&s, &[1e-12, -1e-12, 2.0, 3.0], &fixed).unwrap();
        assert_eq!(split.left_zero, vec![13]);
        assert_eq!(split.right_zero, vec![12]);
    }

    #[test]
    fn sos2_violation_picks_heaviest_adjacent_pair_over_isolated_members() {
        let s = set(SosKind::Sos2, 5);
        // Three consecutive nonzeros [0.2, 0.3, 0.5] plus an isolated 0.4:
        // best adjacent pair is (1, 2) with mass 0.8, leaving 0.2 + 0.4 = 0.6.
        let x = [0.2, 0.3, 0.5, 0.0, 0.4];
        let p = Point {
            value: &|v| x[v - 10],
            fixed_to_zero: &none_fixed,
            zero_tol: None,
        };
        assert!((s.violation(&p) - 0.6).abs() < 1e-15);

        // `values_satisfy` checks the reported values directly.
        let s_direct = SosSet {
            kind: SosKind::Sos1,
            members: vec![0, 1],
            weights: vec![1.0, 2.0],
        };
        assert!(values_satisfy(&[s_direct.clone()], &[1.0, 5e-8], 1e-7));
        assert!(!values_satisfy(&[s_direct], &[1.0, 2e-7], 1e-7));
    }

    #[test]
    fn violation_does_not_cancel_small_members_beside_large_ones() {
        let s1 = set(SosKind::Sos1, 3);
        let x1 = [1e15, 0.0, 1e-6];
        let p1 = Point {
            value: &|v| x1[v - 10],
            fixed_to_zero: &none_fixed,
            zero_tol: None,
        };
        assert_eq!(s1.violation(&p1), 1e-6);

        let s2 = set(SosKind::Sos2, 4);
        let x2 = [1e15, 0.0, 1e-6, 0.0];
        let p2 = Point {
            value: &|v| x2[v - 10],
            fixed_to_zero: &none_fixed,
            zero_tol: None,
        };
        assert_eq!(s2.violation(&p2), 1e-6);

        // Even when the heaviest adjacent pair overflows f64, summing the
        // remaining members directly stays finite rather than `inf - inf`.
        let x3 = [1e308, 1e308, 0.0, 1.0];
        let p3 = Point {
            value: &|v| x3[v - 10],
            fixed_to_zero: &none_fixed,
            zero_tol: None,
        };
        assert_eq!(s2.violation(&p3), 1.0);
    }

    #[test]
    fn equal_weight_sos1_bisects_the_nonzero_span() {
        let s = SosSet {
            kind: SosKind::Sos1,
            members: (10..16).collect(),
            weights: vec![1.0; 6],
        };
        let split = split(&s, &[1.0, 1.0, 1.0, 1.0, 1.0, 1.0], &none_fixed).unwrap();
        assert_eq!(split.left_zero, vec![13, 14, 15]);
        assert_eq!(split.right_zero, vec![10, 11, 12]);
    }
}
