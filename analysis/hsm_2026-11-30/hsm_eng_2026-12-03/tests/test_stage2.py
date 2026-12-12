"""Tests for stage-2 components: future-recoverability index, structural pruning, lead times."""

from __future__ import annotations

from hsm_eng.core import Metrics, Params, State, build_topology, future_recoverability, run_episode
from hsm_eng.experiment import lead_times
from hsm_eng.policies import OptimizerPolicy

TOP = build_topology()
IDX = {c.name: i for i, c in enumerate(TOP.comps)}


def test_r1_is_one_on_healthy_system() -> None:
    # a single extra failure never creates a trap in a healthy system (repair agents and monitors are
    # mutually supported, external probe breaks any detection loop)
    assert future_recoverability(TOP, State()) == 1.0


def test_r1_drops_when_repair_pair_is_damaged() -> None:
    st = State(damaged={IDX["rep1"]})
    assert future_recoverability(TOP, st) < 1.0


def test_pruned_policy_uses_fewer_plan_steps() -> None:
    params = Params(fail_scale=0.0, shock_base=0.0)
    full = run_episode(TOP, OptimizerPolicy(), 4, 40, params, initial_damage={6, 9, 11})
    pruned = run_episode(TOP, OptimizerPolicy(prune=True), 4, 40, params, initial_damage={6, 9, 11})
    assert pruned.plan_steps <= full.plan_steps


def test_lead_time_is_nonnegative_and_bounded() -> None:
    m = Metrics(outage_starts=[30], trap_onsets=[10, 25], margin0_onsets=[5])
    lt = lead_times(m)
    assert lt["outages_with_trap_lead"] == 1
    assert lt["lead_trap_mean"] == 5.0  # 30 - 25 (most recent onset)
    assert lt["outages_with_margin_lead"] == 1  # onset 5 is 25 steps before (within 50) -> counts
    assert lt["lead_margin_mean"] == 25.0
