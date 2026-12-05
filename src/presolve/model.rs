//! The data presolve works on and hands back: the reduction [`Mode`], the
//! in-flight [`Row`] and [`Activity`] views, and the [`Presolved`] result.

use super::params::IMPROVE_REL;
use crate::solver::{CDouble, ROUNDOFF_FLOOR};
use crate::{ComparisonOp, CsVec, VarDomain};

/// Which reduction families are sound for this solve path (see module docs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Lp,
    Mip,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct PresolveStats {
    pub rows_dropped: usize,
    pub bounds_tightened: usize,
    pub vars_fixed: usize,
    pub coeffs_tightened: usize,
    pub passes: usize,
}

#[derive(Debug)]
pub(crate) struct Presolved {
    pub var_mins: Vec<f64>,
    pub var_maxs: Vec<f64>,
    pub constraints: Vec<(CsVec, ComparisonOp, f64)>,
    /// Per row of `constraints`, the index of the input row it came from.
    pub kept_rows: Vec<usize>,
    /// The input rows that `constraints` does not carry as written (dropped,
    /// or rewritten for integer points), unchanged, each with its index among
    /// the input rows. The engine checks the answer against them too
    /// (`Solver::set_presolved_rows`), so a wrong reduction shows at the
    /// boundary, where an LP takes the row over.
    pub validation_rows: Vec<(usize, (CsVec, ComparisonOp, f64))>,
    /// Whether this differs from the model as written: an integer bound
    /// tightened or rounded, or a row dropped or rewritten. A model presolve
    /// did not reduce is solved as written
    /// ([`reduced_model`](super::reduced_model)).
    pub reduced: bool,
    /// Reduction counters, read only by the unit tests (the debug log reads
    /// the working copy), hence the dead-code allowance.
    #[allow(dead_code)]
    pub stats: PresolveStats,
}

/// One row in the two-sided working form `lo <= a·x <= hi`: exactly one side
/// finite for Le/Ge, both equal for Eq. No reduction ever creates a genuinely
/// two-sided row.
pub(crate) struct Row {
    pub(crate) vars: Vec<usize>,
    pub(crate) coeffs: Vec<f64>,
    pub(crate) lo: f64,
    pub(crate) hi: f64,
    /// Sum of the magnitudes folded into `lo`/`hi` by fixed-var substitution.
    /// The folded terms are still terms of the row, so every tolerance of the
    /// row includes it.
    pub(crate) fold_scale: f64,
    /// The signed sum of the fixed terms folded into `lo`/`hi`: the bounds
    /// as written are `lo + shift` and `hi + shift` (see [`Row::rhs_mag`]).
    pub(crate) shift: f64,
    /// The `(var, coefficient)` terms substituted out of `vars`/`coeffs`.
    /// Folding changes only presolve's view of the row: the engine gets the
    /// fixed terms back, since only with them does the row keep the
    /// tolerance of its full magnitude.
    pub(crate) folded: Vec<(usize, f64)>,
    pub(crate) alive: bool,
    /// Index of this row in the input `constraints` slice.
    pub(crate) orig: u32,
    /// Whether coefficient tightening rewrote the row. Every other surviving
    /// row is emitted as its input row, byte-identical.
    pub(crate) coeffs_touched: bool,
    /// The binding branch of the row's rewrites that shrink its bound, if
    /// any.
    pub(crate) binding: Option<Binding>,
}

/// The binding branch of a row's coefficient-tightening rewrites that shrink
/// its bound, their binaries at one (`Work::rewrite_room`): its magnitude over
/// the bound, counted by [`Row::rhs_mag`] (which substitution leaves
/// unchanged), and the binaries' terms.
pub(crate) struct Binding {
    /// The rewritten binaries.
    pub(crate) binaries: Vec<usize>,
    /// `|b| + Σ|a_k|` over the bound and the binaries' coefficients as
    /// written, and as rewritten (the bound before its relaxation).
    pub(crate) written: f64,
    pub(crate) rewritten: f64,
    /// The relaxation of the bound, at the fixed terms folded so far.
    pub(crate) kept: f64,
}

impl Row {
    /// Input row `orig`, `coeffs op rhs`, in the working form, nothing folded
    /// or rewritten yet.
    pub(crate) fn as_written(orig: usize, coeffs: &CsVec, op: ComparisonOp, rhs: f64) -> Self {
        let (lo, hi) = match op {
            ComparisonOp::Le => (f64::NEG_INFINITY, rhs),
            ComparisonOp::Ge => (rhs, f64::INFINITY),
            ComparisonOp::Eq => (rhs, rhs),
        };
        Row {
            vars: coeffs.indices().to_vec(),
            coeffs: coeffs.data().to_vec(),
            lo,
            hi,
            fold_scale: 0.0,
            shift: 0.0,
            folded: Vec::new(),
            alive: true,
            orig: orig as u32,
            coeffs_touched: false,
            binding: None,
        }
    }

    /// The magnitude of row bound `b` (`lo` or `hi`) as the engine sees it:
    /// the right-hand side as written, fixed terms not substituted out, since
    /// the engine evaluates the row with those terms in it.
    pub(crate) fn rhs_mag(&self, b: f64) -> f64 {
        (b + self.shift).abs()
    }

    /// Var `v`'s coefficient, among the terms or the fixed terms folded out.
    pub(crate) fn coeff(&self, v: usize) -> Option<f64> {
        let terms = self.vars.iter().zip(&self.coeffs);
        let folded = self.folded.iter().map(|(u, a)| (u, a));
        terms.chain(folded).find(|&(&u, _)| u == v).map(|(_, &a)| a)
    }
}

/// Row activity bounds over a bound set, with counts of infinite
/// contributions (a term's implied bound exists exactly when the rest of the
/// row has no infinite contribution on that side).
pub(crate) struct Activity {
    pub(crate) l: f64,
    pub(crate) u: f64,
    pub(crate) ninf_l: u32,
    pub(crate) ninf_u: u32,
    /// Sum of |finite minimum contributions|: with the row bound and the
    /// fold scale, the row's magnitude at its minimum-activity corner.
    pub(crate) abs_l: f64,
    /// Same for the maximum-activity corner.
    pub(crate) abs_u: f64,
    /// `Σ|a_j| · bound_tol_j` at the minimum-activity corner: how far below
    /// `l` the activity of a point the engine may return can reach.
    pub(crate) slack_l: f64,
    /// The same at the maximum-activity corner, beyond `u`.
    pub(crate) slack_u: f64,
    /// The widest range of a term over the box, infinite where a bound is:
    /// no bound the row implies on a var is tighter than the var's own
    /// unless this exceeds the room between a side and the corner it is
    /// read against.
    pub(crate) widest: f64,
}

/// The bound a row implies on one of its vars ([`Activity::implied`]).
pub(crate) struct Implied {
    /// The bound, before its relaxation.
    pub(crate) bound: f64,
    /// How far outward the bound moves, in the var's units, to hold for
    /// every point the engine may return.
    pub(crate) relax: f64,
    /// Whether it is an upper bound.
    pub(crate) upper: bool,
}

/// What an implied bound makes of its var's bounds ([`Implied::tightening`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Tightening {
    /// Nothing: the bounds are as tight, or tighter by a sliver only.
    None,
    /// The bound moves here.
    To(f64),
    /// No value is left: a proof of infeasibility.
    Empty,
}

impl Implied {
    /// What the bound, relaxed, makes of a var with the given `emitted` and
    /// `working` bounds (`(lo, hi)` each).
    ///
    /// An `integer` var's is rounded inward and counts where it removes an
    /// integer from the emitted range; an integral range left empty is a
    /// proof. A continuous var's counts where it improves the working bound
    /// by more than ulp-level churn; one that crosses the other working
    /// bound is a proof beyond `opposite_tol`, the tolerance the engine
    /// holds the var to that bound within, and nothing within it (the
    /// solver handles slivers).
    pub(crate) fn tightening(
        &self,
        integer: bool,
        emitted: (f64, f64),
        working: (f64, f64),
        opposite_tol: f64,
    ) -> Tightening {
        if !self.bound.is_finite() {
            return Tightening::None;
        }
        // Relaxed outward, and for an integer var rounded inward.
        let relaxed = if self.upper {
            self.bound + self.relax
        } else {
            self.bound - self.relax
        };
        let bound = match (integer, self.upper) {
            (false, _) => relaxed,
            (true, true) => relaxed.floor(),
            (true, false) => relaxed.ceil(),
        };
        // A lower bound on a var is an upper bound on its negation: one
        // rule, read through the sign.
        let sign = if self.upper { 1.0 } else { -1.0 };
        let (emitted_hi, working_lo, working_hi) = if self.upper {
            (emitted.1, working.0, working.1)
        } else {
            (-emitted.0, -working.1, -working.0)
        };
        let mirrored = sign * bound;
        if integer {
            if mirrored < emitted_hi - 0.5 {
                if mirrored < working_lo - 0.5 {
                    return Tightening::Empty;
                }
                return Tightening::To(bound);
            }
        } else if mirrored < working_hi - IMPROVE_REL * mirrored.abs().max(1.0) {
            if mirrored < working_lo {
                if working_lo - mirrored > opposite_tol {
                    return Tightening::Empty;
                }
                return Tightening::None;
            }
            return Tightening::To(bound);
        }
        Tightening::None
    }
}

impl Activity {
    /// The activity range of `terms`, each a `(var, coefficient)`, over the
    /// box `[lo, hi]`. `bound_tol(var, upper)` is the tolerance within which
    /// the engine holds the var to its upper bound (`upper`) or its lower.
    /// A sum of finite terms that leaves the range of `f64` is not a number:
    /// it compares with nothing, so nothing is decided on it.
    pub(crate) fn over(
        terms: impl Iterator<Item = (usize, f64)>,
        lo: &[f64],
        hi: &[f64],
        bound_tol: impl Fn(usize, bool) -> f64,
    ) -> Activity {
        let mut act = Activity {
            l: 0.0,
            u: 0.0,
            ninf_l: 0,
            ninf_u: 0,
            abs_l: 0.0,
            abs_u: 0.0,
            slack_l: 0.0,
            slack_u: 0.0,
            widest: 0.0,
        };
        // Summed compensated: the round-off of the sums is then that of
        // their terms, whatever the length of the row.
        let (mut l, mut u) = (CDouble::default(), CDouble::default());
        for (v, a) in terms {
            let (cmin, cmax) = term_range(a, lo[v], hi[v]);
            if cmin.is_finite() {
                l.add(cmin);
                act.abs_l += cmin.abs();
            } else {
                act.ninf_l += 1;
            }
            if cmax.is_finite() {
                u.add(cmax);
                act.abs_u += cmax.abs();
            } else {
                act.ninf_u += 1;
            }
            // At the minimum corner the var sits at its lower bound when
            // its coefficient is positive, at its upper bound otherwise.
            act.slack_l += a.abs() * bound_tol(v, a < 0.0);
            act.slack_u += a.abs() * bound_tol(v, a > 0.0);
            act.widest = act.widest.max(cmax - cmin);
        }
        act.l = l.value();
        act.u = u.value();
        act
    }

    /// The bound that one side of a row implies on the var of its term
    /// `a·x`, `x` in `[lo, hi]`, given the row's activity range `self`: its
    /// upper side `side` (`upper_side`) against the least the rest of the
    /// row can be, or its lower side against the most. `None` where the rest
    /// is unbounded on that side.
    ///
    /// The bound is relaxed by the row's budget at the corner where it is
    /// attained (this term at the bound, the rest at its extreme), by the
    /// round-off of computing the rest by cancellation against this term's
    /// own range, and by the bound slack, so that it holds for every point
    /// the engine may return. `side_mag` is the magnitude of the side as the
    /// engine sees it, `folded` that of the row's terms the activity was not
    /// taken over, and `budget` the engine's budget for the row at a
    /// magnitude.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn implied(
        &self,
        a: f64,
        lo: f64,
        hi: f64,
        side: f64,
        upper_side: bool,
        side_mag: f64,
        folded: f64,
        budget: impl Fn(f64) -> f64,
    ) -> Option<Implied> {
        let (cmin, cmax) = term_range(a, lo, hi);
        // The term's own extreme, and the row's on that side.
        let (own, total, ninf, abs, slack) = if upper_side {
            (cmin, self.l, self.ninf_l, self.abs_l, self.slack_l)
        } else {
            (cmax, self.u, self.ninf_u, self.abs_u, self.slack_u)
        };
        let rest = if own.is_finite() {
            (ninf == 0).then_some(total - own)?
        } else {
            (ninf == 1).then_some(total)?
        };
        let rest_abs = abs - if own.is_finite() { own.abs() } else { 0.0 };
        let mag = side_mag + rest_abs.max(0.0) + (side - rest).abs() + folded;
        Some(Implied {
            bound: (side - rest) / a,
            relax: (budget(mag) + ROUNDOFF_FLOOR * abs + slack) / a.abs(),
            upper: (a > 0.0) == upper_side,
        })
    }
}

pub(crate) fn is_int_domain(d: &VarDomain) -> bool {
    matches!(d, VarDomain::Integer | VarDomain::Boolean)
}

/// Contribution range of one term given the var's bounds.
pub(crate) fn term_range(a: f64, lo: f64, hi: f64) -> (f64, f64) {
    if a > 0.0 {
        (a * lo, a * hi)
    } else {
        (a * hi, a * lo)
    }
}
