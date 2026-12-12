"""Tests for hsm_eng.repair (protocol A3).

Theorem (exact, unlimited time, repairers never removed by repair):
  full recovery is reachable from damage X  iff  X is empty or some unit outside X has kind K.
Proof: if a live repairer exists, repair the dead units one by one; the repairer stays alive.
If none exists, no repair action is possible.
"""

from __future__ import annotations

import random

from hsm_eng.repair import repair_times


def test_full_recovery_iff_live_repairer_exists() -> None:
    rng = random.Random(7)
    for _ in range(300):
        K = rng.randint(1, 2)
        N = rng.randint(1, 6)
        caps = [frozenset(k for k in range(K + 1) if rng.random() < 0.5) for _ in range(N)]
        r = [0] * K
        dead = [u for u in range(N) if rng.random() < 0.5]
        _, t_full = repair_times(caps, r, dead)
        live_repairer = any(K in caps[u] for u in range(N) if u not in dead)
        expected = (not dead) or live_repairer
        assert (t_full is not None) == expected, (caps, dead)


def test_dedicated_repairers_recover_in_one_step_when_all_repairable() -> None:
    # 2 service units {0}, 2 repairers {1}: killing one service unit is repaired in one step
    caps = [frozenset({0}), frozenset({0}), frozenset({1}), frozenset({1})]
    # r=[2]: both service units are needed, so service is down until the repair step.
    # (With r=[1] service is still up at t=0 and t_svc=0 is correct; the first draft expected 1.)
    t_svc, t_full = repair_times(caps, [2], dead=[0])
    assert t_full == 1
    assert t_svc == 1
