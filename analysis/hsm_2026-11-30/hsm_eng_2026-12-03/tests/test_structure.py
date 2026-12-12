"""Checks for hsm_eng.structure: closure theorem against a brute-force reference.

Run: python -m pytest tests/test_structure.py -q
"""

from __future__ import annotations

import random

from hsm_eng.core import build_topology
from hsm_eng.stage3 import _sets
from hsm_eng.structure import (
    brute_repairable,
    has_trap,
    largest_trap_sets,
    repairable_set,
    unrecoverable_residue,
)


def _random_graph(rng: random.Random, n: int) -> tuple[list[frozenset[int]], list[frozenset[int]]]:
    def inputs() -> frozenset[int]:
        k = rng.randint(1, 3)
        return frozenset(rng.sample(range(n), min(k, n)))

    return [inputs() for _ in range(n)], [inputs() for _ in range(n)]


def test_closure_matches_bruteforce_on_random_graphs():
    rng = random.Random(1)
    checked = 0
    for _ in range(300):
        n = rng.randint(2, 8)
        Rs, Ds = _random_graph(rng, n)
        for mask in range(1 << n):
            X = frozenset(i for i in range(n) if mask >> i & 1)
            assert unrecoverable_residue(Rs, Ds, X) == brute_repairable(Rs, Ds, X)
            assert repairable_set(Rs, Ds, X) == X - brute_repairable(Rs, Ds, X)
            checked += 1
    assert checked > 10_000


def test_empty_damage_has_no_trap():
    Rs = [frozenset({1}), frozenset({0})]
    Ds = [frozenset({1}), frozenset({0})]
    assert largest_trap_sets(Rs, Ds, []) == frozenset()
    assert not has_trap(Rs, Ds, [])


def test_mutual_pair_without_functional_inputs_is_a_trap():
    # components 0 and 1 repair and detect only each other; with both damaged, neither is repairable
    Rs = [frozenset({1}), frozenset({0}), frozenset({2})]
    Ds = [frozenset({1}), frozenset({0}), frozenset({2})]
    assert largest_trap_sets(Rs, Ds, {0, 1}) == frozenset({0, 1})
    assert has_trap(Rs, Ds, {0, 1})
    # component 2 has a functional input (3 is not damaged, not in X) only if it exists; here it is
    # its own input, so {2} alone is a trap too
    assert largest_trap_sets(Rs, Ds, {2}) == frozenset({2})


def test_reference_topology_random_subsets_match_bruteforce():
    top = build_topology()
    Rs, Ds = _sets(top)
    rng = random.Random(2)
    for _ in range(2000):
        size = rng.randint(0, top.n)
        X = frozenset(rng.sample(range(top.n), size))
        assert unrecoverable_residue(Rs, Ds, X) == brute_repairable(Rs, Ds, X)
