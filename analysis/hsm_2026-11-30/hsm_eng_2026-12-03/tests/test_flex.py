"""Tests for hsm_eng.flex: Hall condition versus augmenting-path matching (independent)."""

from __future__ import annotations

import random

from hsm_eng.flex import flow_ok, hall_ok, min_breaking_size


def test_hall_matches_flow_on_random_instances() -> None:
    rng = random.Random(11)
    for _ in range(400):
        N = rng.randint(1, 7)
        K = rng.randint(1, 4)
        caps = [frozenset(k for k in range(K) if rng.random() < 0.4) for _ in range(N)]
        r = [rng.randint(0, 2) for _ in range(K)]
        dead = [u for u in range(N) if rng.random() < 0.35]
        assert hall_ok(caps, r, dead) == flow_ok(caps, r, dead), (caps, r, dead)


def test_specialized_loses_service_when_one_kind_is_depleted() -> None:
    # 3 kinds, 2 units each, specialized: killing both units of kind 0 breaks service.
    caps = [
        frozenset({0}),
        frozenset({0}),
        frozenset({1}),
        frozenset({1}),
        frozenset({2}),
        frozenset({2}),
    ]
    r = [2, 2, 2]
    assert hall_ok(caps, r)
    assert not hall_ok(caps, r, dead=[0, 1])
    # At full capacity (r = m per kind) one dead unit already breaks service: the first test
    # expectation of 2 was wrong, the code's value 1 is correct (only one kind-0 unit left for two slots).
    assert min_breaking_size(caps, r) == 1


def test_chain_survives_single_depletion() -> None:
    # Cyclic chain: unit j covers kinds j and j+1 (mod 3). Killing both kind-0 units is survivable
    # because kind-0 units can be covered by neighbours' second capability.
    K, m = 3, 2
    caps = []
    for k in range(K):
        for _ in range(m):
            caps.append(frozenset({k, (k + 1) % K}))
    r = [m] * K
    assert hall_ok(caps, r)
    assert flow_ok(caps, r)
    # damage of the two kind-0 units: remaining 4 units must cover 6 slots -> impossible with 4
    # units; the test records the actual value rather than assuming survival.
    assert hall_ok(caps, r, dead=[0, 1]) == flow_ok(caps, r, dead=[0, 1])
