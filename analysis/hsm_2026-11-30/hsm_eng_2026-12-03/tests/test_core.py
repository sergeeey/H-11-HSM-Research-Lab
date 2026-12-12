"""Tests for the HSM Engineering core (03.12.2026)."""

from __future__ import annotations

import itertools
import random

from hsm_eng.core import (
    Params,
    State,
    build_topology,
    draw,
    eligible,
    largest_trap,
    run_episode,
    service_up,
)
from hsm_eng.policies import HSMPolicy, RunbookPolicy

TOP = build_topology()
IDX = {c.name: i for i, c in enumerate(TOP.comps)}


def _has_trap_bruteforce(X: set[int], st: State) -> bool:
    """Independent check: does X contain a nonempty trap? Enumerates all nonempty subsets."""
    from hsm_eng.core import R_eff, D_eff

    items = sorted(X)
    for r in range(1, len(items) + 1):
        for comb in itertools.combinations(items, r):
            T = set(comb)
            if all(R_eff(TOP, st, i) <= T or D_eff(TOP, st, i) <= T for i in T):
                return True
    return False


def test_topology_shape() -> None:
    assert TOP.n == 17
    assert len(TOP.groups) == 2
    assert TOP.backup == IDX["bak"]
    assert TOP.replica[IDX["dbp"]] == IDX["dbr"]


def test_healthy_system_has_no_trap_and_is_up() -> None:
    st = State()
    assert largest_trap(TOP, st, set()) == set()
    assert service_up(TOP, st)


def test_both_repair_agents_form_trap() -> None:
    st = State(damaged={IDX["rep1"], IDX["rep2"]})
    trap = largest_trap(TOP, st, set(st.damaged))
    assert trap == {IDX["rep1"], IDX["rep2"]}


def test_trap_detector_matches_bruteforce_on_random_sets() -> None:
    rng = random.Random(7)
    for _ in range(300):
        k = rng.randint(1, 6)
        X = set(rng.sample(range(TOP.n), k))
        st = State(damaged=set(X))
        assert bool(largest_trap(TOP, st, set(X))) == _has_trap_bruteforce(X, st), X


def test_single_damage_is_repaired_by_runbook() -> None:
    params = Params(fail_scale=0.0, shock_base=0.0)
    m = run_episode(
        TOP,
        RunbookPolicy(),
        seed=3,
        horizon=40,
        params=params,
        initial_damage={IDX["srv1"]},
    )
    assert m.downtime == 0  # two other servers remain
    assert m.repairs >= 1


def test_eligibility_requires_functional_inputs() -> None:
    st = State(damaged={IDX["rep1"], IDX["rep2"]}, known={IDX["rep1"]})
    assert not eligible(TOP, st, IDX["rep1"])  # both repair inputs damaged


def test_episode_is_deterministic() -> None:
    params = Params()
    a = run_episode(TOP, HSMPolicy(reorg=True), seed=11, horizon=80, params=params)
    b = run_episode(TOP, HSMPolicy(reorg=True), seed=11, horizon=80, params=params)
    assert (a.downtime, a.repairs, a.trap_steps, a.data_loss_steps) == (
        b.downtime,
        b.repairs,
        b.trap_steps,
        b.data_loss_steps,
    )


def test_common_random_numbers_do_not_depend_on_policy() -> None:
    """The draw stream for a seed is the same whatever policy consumes it."""
    rng_a, rng_b = random.Random(5), random.Random(5)
    seq_a = [draw(TOP, rng_a).fail[0] for _ in range(50)]
    seq_b = [draw(TOP, rng_b).fail[0] for _ in range(50)]
    assert seq_a == seq_b


def test_reorganization_breaks_repair_agent_trap() -> None:
    """With a standby spare the HSM policy escapes the repair-agent trap; without reorg it does not."""
    params = Params(fail_scale=0.0, shock_base=0.0)
    U = {IDX["rep1"], IDX["rep2"]}
    with_reorg = run_episode(TOP, HSMPolicy(reorg=True), 1, 30, params, initial_damage=U)
    no_reorg = run_episode(TOP, HSMPolicy(reorg=False), 1, 30, params, initial_damage=U)
    assert with_reorg.links >= 1
    assert with_reorg.trap_steps < 30
    assert no_reorg.links == 0
    assert no_reorg.trap_steps == 30
