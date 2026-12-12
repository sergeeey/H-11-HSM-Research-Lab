"""Tests for the functional potential scanner and policies (03.12.2026)."""

from __future__ import annotations

from hsm_eng.core import Params, State, View, build_topology, eligible, run_episode
from hsm_eng.policies import HSMPolicy, OptimizerPolicy, RunbookPolicy
from hsm_eng.scanner import CONFIRMED, IMPOSSIBLE, PREDICTED, scan, standard_scenarios

TOP = build_topology()
SC = standard_scenarios(TOP)


def _status(findings, cap: str) -> str:
    for f in findings:
        if f.capability == cap:
            return f.status
    raise KeyError(cap)


def test_single_server_is_confirmed_by_simulation() -> None:
    f = scan(TOP, "single_server", SC["single_server"], simulate=True, seeds=5, horizon=40)
    assert _status(f, "service_up") == CONFIRMED


def test_repair_agent_pair_is_proven_impossible_for_fixed_structure() -> None:
    f = scan(TOP, "both_repair_agents", SC["both_repair_agents"], reorg=False, simulate=False)
    assert _status(f, "mechanism:repair") == IMPOSSIBLE


def test_repair_agent_pair_keeps_service_up() -> None:
    # repair agents are not required by the service profile, so the service stays up
    f = scan(
        TOP,
        "both_repair_agents",
        SC["both_repair_agents"],
        reorg=True,
        simulate=True,
        seeds=5,
        horizon=40,
    )
    assert _status(f, "service_up") == CONFIRMED


def test_monitor_pair_without_simulation_is_predicted_not_confirmed() -> None:
    # external probe is functional, so the monitor pair is not a trap; without a simulation the
    # scanner must answer PREDICTED, not CONFIRMED
    f = scan(TOP, "both_monitors", SC["both_monitors"], reorg=False, simulate=False)
    assert _status(f, "mechanism:monitor") == PREDICTED


def test_monitor_pair_is_confirmed_by_simulation() -> None:
    f = scan(
        TOP, "both_monitors", SC["both_monitors"], reorg=False, simulate=True, seeds=8, horizon=40
    )
    assert _status(f, "mechanism:monitor") == CONFIRMED


def test_policies_choose_only_eligible_targets() -> None:
    st = State(damaged={6}, known={6})
    view = View(TOP, st, Params())
    acts, _ = RunbookPolicy().decide(view, None)
    for a in acts:
        assert a[0] == "start" and eligible(TOP, st, a[1])


def test_optimizer_runs_and_is_reproducible() -> None:
    params = Params(fail_scale=0.0, shock_base=0.0)
    a = run_episode(TOP, OptimizerPolicy(), 2, 30, params, initial_damage={6, 9})
    b = run_episode(TOP, OptimizerPolicy(), 2, 30, params, initial_damage={6, 9})
    assert a.repairs == b.repairs and a.downtime == b.downtime


def test_hsm_no_worse_than_runbook_on_small_damage() -> None:
    params = Params(fail_scale=0.0, shock_base=0.0)
    for s in range(1, 6):
        r = run_episode(TOP, RunbookPolicy(), s, 40, params, initial_damage={9, 11})
        h = run_episode(TOP, HSMPolicy(reorg=True), s, 40, params, initial_damage={9, 11})
        assert h.downtime <= r.downtime
