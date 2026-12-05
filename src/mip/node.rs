//! Plain-data branch & bound tree nodes, and the list of the open ones.

use crate::solver::Basis;
use std::cmp::Ordering;
use std::collections::BTreeSet;
use std::sync::Arc;

/// One open node of the search tree. Contains no solver machinery — applying
/// `bound_changes` on top of the root bounds plus loading `basis` fully
/// reconstructs the node's starting state.
#[derive(Clone, Debug)]
pub(crate) struct Node {
    /// Bound changes from the root: per changed var, its bounds from the
    /// last change to it.
    pub bound_changes: BoundChanges,
    /// Optimal basis of the parent node (dual-feasible warm start after tightening).
    pub basis: Basis,
    /// Parent's LP objective in internal (minimize) space: a lower bound on
    /// the objective of this node's points up to the vertex freedom of the
    /// LP (ARCHITECTURE §7.1), used for pruning before any LP work.
    pub lp_bound: f64,
    /// `lp_bound` less the parent's dual slack (`MipState::lattice_bound`): a
    /// lower bound on the objective of every point of this node that meets
    /// its rows and bounds exactly, which the objective lattice rounds up.
    pub lattice_bound: f64,
    pub depth: u32,
    /// Sequence number of the branching that created this node; used to detect
    /// "the solver is already at my parent's optimum" (warm dive).
    pub parent_id: u64,
    /// Which variable this node's creating branch changed. Root-like nodes that
    /// do not represent a variable branch carry `None` and cannot update a
    /// variable pseudocost.
    pub branch_var: Option<usize>,
    /// Direction and parent fractionality for a variable branch.
    pub branch_up: bool,
    pub branch_frac: f64,
    /// How many of the lowest layers of `bound_changes` hold bounds no node
    /// propagation has read (`super::propagate`): the node's own entry and,
    /// where its parent's reduced costs tightened any, theirs. Zero once the
    /// node's rows have been read.
    pub fresh_layers: u8,
}

/// A node's bound changes from the root, as `(var, lo, hi)` entries in
/// layers: its own over its parent's. The nodes below a branching share the
/// layers above it, so an entry is held once, however many nodes inherit it.
#[derive(Clone, Default)]
pub(crate) struct BoundChanges(Option<Arc<Layer>>);

struct Layer {
    parent: BoundChanges,
    /// Sorted by var, one entry per var. An entry replaces the one a layer
    /// above holds for its var.
    entries: Vec<(usize, f64, f64)>,
    /// The entries held along the chain, this layer's included.
    stored: usize,
}

impl BoundChanges {
    /// These changes with `entries` over them: sorted by var, one entry per
    /// var, each replacing any entry of its var here.
    pub(crate) fn with(&self, entries: Vec<(usize, f64, f64)>) -> Self {
        debug_assert!(
            entries.windows(2).all(|pair| pair[0].0 < pair[1].0),
            "bound changes out of var order or with a var twice"
        );
        if entries.is_empty() {
            return self.clone();
        }
        Self(Some(Arc::new(Layer {
            stored: self.stored() + entries.len(),
            parent: self.clone(),
            entries,
        })))
    }

    /// The entries held along the chain, replaced ones included: what
    /// [`Self::flatten`] reads.
    pub(crate) fn stored(&self) -> usize {
        self.0.as_ref().map_or(0, |layer| layer.stored)
    }

    /// One entry per changed var, the one of the lowest layer that names it,
    /// sorted by var.
    pub(crate) fn flatten(&self) -> Vec<(usize, f64, f64)> {
        let mut entries = Vec::with_capacity(self.stored());
        let mut next = &self.0;
        while let Some(layer) = next {
            entries.extend_from_slice(&layer.entries);
            next = &layer.parent.0;
        }
        // The sort is stable: of a var's entries the lowest layer's comes
        // first, and is the one kept.
        entries.sort_by_key(|&(var, _, _)| var);
        entries.dedup_by_key(|&mut (var, _, _)| var);
        entries
    }

    /// The vars of the lowest `layers` layers, the node's own first.
    pub(crate) fn lowest_vars(&self, layers: u8) -> Vec<usize> {
        let mut vars = Vec::new();
        let mut next = &self.0;
        for _ in 0..layers {
            let Some(layer) = next else { break };
            vars.extend(layer.entries.iter().map(|&(var, _, _)| var));
            next = &layer.parent.0;
        }
        vars
    }

    /// The same changes held as one layer, nothing replaced along it.
    pub(crate) fn collapsed(&self) -> Self {
        Self::default().with(self.flatten())
    }
}

impl std::fmt::Debug for BoundChanges {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.flatten()).finish()
    }
}

impl Drop for Layer {
    /// Frees the layers above that nothing else holds one by one: dropping
    /// them through their links would recurse once per layer, and a chain
    /// is as long as its node is deep.
    fn drop(&mut self) {
        let mut next = self.parent.0.take();
        while let Some(layer) = next {
            let Ok(mut layer) = Arc::try_unwrap(layer) else {
                break;
            };
            next = layer.parent.0.take();
        }
    }
}

/// The open nodes of a search: a list in push order, which a dive pops from
/// the end, and an index of `(lp_bound, position)` kept in step with it, so
/// that the lowest bound and the first node holding it are read without a
/// pass over the list.
///
/// The index orders bounds as `<` does, `-0.0` with `0.0`, and ties by
/// position: the first of the lowest bounds is the node a scan with a strict
/// `<` picks. No bound is NaN, which `<` does not order: the search refuses
/// a node LP whose objective is not finite (`super::search::node_objective`).
#[derive(Clone, Debug, Default)]
pub(crate) struct OpenNodes {
    nodes: Vec<Node>,
    index: BTreeSet<(BoundKey, usize)>,
}

/// A node bound as the index orders it: `f64::total_cmp`, with `-0.0` read
/// as `0.0` so that the two compare equal, as under `<`.
#[derive(Clone, Copy, Debug)]
struct BoundKey(f64);

impl BoundKey {
    fn of(bound: f64) -> Self {
        BoundKey(if bound == 0.0 { 0.0 } else { bound })
    }
}

impl PartialEq for BoundKey {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for BoundKey {}

impl PartialOrd for BoundKey {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for BoundKey {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

impl OpenNodes {
    pub(crate) fn len(&self) -> usize {
        self.nodes.len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    #[cfg(test)]
    pub(crate) fn iter(&self) -> std::slice::Iter<'_, Node> {
        self.nodes.iter()
    }

    pub(crate) fn push(&mut self, node: Node) {
        debug_assert!(!node.lp_bound.is_nan(), "an open node's bound is NaN");
        self.enter(node.lp_bound, self.nodes.len());
        self.nodes.push(node);
    }

    pub(crate) fn clear(&mut self) {
        self.nodes.clear();
        self.index.clear();
    }

    /// Remove the node at `at`, the last node taking its place, as
    /// `Vec::swap_remove`.
    pub(crate) fn swap_remove(&mut self, at: usize) -> Node {
        let last = self.nodes.len() - 1;
        self.leave(self.nodes[at].lp_bound, at);
        if at != last {
            let moved = self.nodes[last].lp_bound;
            self.leave(moved, last);
            self.enter(moved, at);
        }
        self.nodes.swap_remove(at)
    }

    /// Swap the nodes at `a` and `b`, as `slice::swap`.
    pub(crate) fn swap(&mut self, a: usize, b: usize) {
        if a == b {
            return;
        }
        let (bound_a, bound_b) = (self.nodes[a].lp_bound, self.nodes[b].lp_bound);
        self.leave(bound_a, a);
        self.leave(bound_b, b);
        self.enter(bound_a, b);
        self.enter(bound_b, a);
        self.nodes.swap(a, b);
    }

    /// The position of the first node with the lowest bound.
    pub(crate) fn best(&self) -> Option<usize> {
        self.index.first().map(|&(_, at)| at)
    }

    /// The lowest bound of an open node, `None` when there is none.
    pub(crate) fn min_bound(&self) -> Option<f64> {
        self.best().map(|at| self.nodes[at].lp_bound)
    }

    /// Index a node with `bound` at position `at`.
    fn enter(&mut self, bound: f64, at: usize) {
        let fresh = self.index.insert((BoundKey::of(bound), at));
        debug_assert!(fresh, "the index held position {at} already");
    }

    /// Drop the index entry of the node with `bound` at position `at`.
    fn leave(&mut self, bound: f64, at: usize) {
        let held = self.index.remove(&(BoundKey::of(bound), at));
        debug_assert!(held, "the index did not hold position {at}");
    }
}

impl std::ops::Index<usize> for OpenNodes {
    type Output = Node;

    fn index(&self, at: usize) -> &Node {
        &self.nodes[at]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_layer_replaces_the_entries_of_its_vars_and_adds_the_others() {
        let root = BoundChanges::default();
        assert_eq!(root.flatten(), vec![]);
        assert_eq!(root.stored(), 0);

        let parent = root.with(vec![(1, 0.0, 1.0), (3, 0.0, 7.0)]);
        let child = parent.with(vec![(0, -1.0, 0.0), (3, 2.0, 5.0)]);
        let grandchild = child.with(vec![(3, 4.0, 4.0), (5, 6.0, 9.0)]);
        assert_eq!(parent.flatten(), vec![(1, 0.0, 1.0), (3, 0.0, 7.0)]);
        assert_eq!(
            child.flatten(),
            vec![(0, -1.0, 0.0), (1, 0.0, 1.0), (3, 2.0, 5.0)]
        );
        assert_eq!(
            grandchild.flatten(),
            vec![(0, -1.0, 0.0), (1, 0.0, 1.0), (3, 4.0, 4.0), (5, 6.0, 9.0)]
        );
        assert_eq!(grandchild.stored(), 6);
        assert_eq!(format!("{child:?}"), format!("{:?}", child.flatten()));
    }

    #[test]
    fn no_entries_add_no_layer_and_a_collapse_keeps_the_changes() {
        let parent = BoundChanges::default().with(vec![(2, 0.0, 1.0)]);
        let same = parent.with(Vec::new());
        assert!(Arc::ptr_eq(
            parent.0.as_ref().unwrap(),
            same.0.as_ref().unwrap()
        ));

        let deep = parent
            .with(vec![(2, 0.0, 0.0), (4, 1.0, 3.0)])
            .with(vec![(4, 2.0, 3.0)]);
        let collapsed = deep.collapsed();
        assert_eq!(deep.stored(), 4);
        assert_eq!(collapsed.stored(), 2);
        assert_eq!(collapsed.flatten(), deep.flatten());
        assert_eq!(collapsed.flatten(), vec![(2, 0.0, 0.0), (4, 2.0, 3.0)]);
    }

    /// Two children of a branching hold the layers above it once, and a
    /// chain far longer than the stack is deep is read and freed.
    #[test]
    fn layers_are_shared_and_a_long_chain_is_freed() {
        let base = BoundChanges::default().with(vec![(0, 0.0, 1.0), (1, 0.0, 1.0)]);
        let (down, up) = (
            base.with(vec![(2, 0.0, 0.0)]),
            base.with(vec![(2, 1.0, 1.0)]),
        );
        let parent_of = |changes: &BoundChanges| changes.0.as_ref().unwrap().parent.0.clone();
        assert!(Arc::ptr_eq(
            &parent_of(&down).unwrap(),
            &parent_of(&up).unwrap()
        ));

        let mut chain = BoundChanges::default();
        for level in 0..1_000_000 {
            chain = chain.with(vec![(level % 3, level as f64, level as f64)]);
        }
        assert_eq!(chain.stored(), 1_000_000);
        assert_eq!(
            chain.flatten(),
            vec![
                (0, 999_999.0, 999_999.0),
                (1, 999_997.0, 999_997.0),
                (2, 999_998.0, 999_998.0)
            ]
        );
        drop(chain);
    }

    fn node(lp_bound: f64, depth: u32) -> Node {
        Node {
            bound_changes: BoundChanges::default(),
            basis: Basis(Vec::new()),
            lp_bound,
            lattice_bound: lp_bound,
            depth,
            parent_id: 0,
            branch_var: None,
            branch_up: false,
            branch_frac: 1.0,
            fresh_layers: 0,
        }
    }

    /// The first position of the lowest bound by a scan under a strict `<`:
    /// the node the index must name.
    fn scanned_best(open: &OpenNodes) -> Option<usize> {
        if open.is_empty() {
            return None;
        }
        let mut best = 0;
        for i in 0..open.len() {
            if open[i].lp_bound < open[best].lp_bound {
                best = i;
            }
        }
        Some(best)
    }

    /// Through random pushes, removals, swaps and clears, with ties, zeros
    /// of both signs and infinite bounds, the index names the node the scan
    /// would, and its bound.
    #[test]
    fn the_index_picks_the_node_a_scan_would() {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let bounds = [-1.0, 0.0, -0.0, 0.5, 2.0, f64::INFINITY, f64::NEG_INFINITY];
        let mut open = OpenNodes::default();
        for step in 0..20_000u32 {
            match next() % 10 {
                0..=4 => open.push(node(bounds[(next() % 7) as usize], step)),
                5..=6 if !open.is_empty() => {
                    let at = (next() % open.len() as u64) as usize;
                    open.swap_remove(at);
                }
                7 if open.len() > 1 => {
                    let a = (next() % open.len() as u64) as usize;
                    let b = (next() % open.len() as u64) as usize;
                    open.swap(a, b);
                }
                8 if next() % 50 == 0 => open.clear(),
                _ => {}
            }
            assert_eq!(open.best(), scanned_best(&open), "step {step}");
            assert_eq!(open.index.len(), open.len());
            if let Some(at) = open.best() {
                assert_eq!(open.min_bound(), Some(open[at].lp_bound));
            }
        }
    }
}
