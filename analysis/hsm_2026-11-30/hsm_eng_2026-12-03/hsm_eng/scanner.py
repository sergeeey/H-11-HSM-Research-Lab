"""HSM Functional Potential Scanner (03.12.2026).

For a damage scenario U on a topology, reports each capability with exactly one of four statuses:

* CONFIRMED         - observed at t=0, or reached in EVERY simulated replicate from U (no new faults,
                      stochastic detection and repair, HSM policy). Evidence: replicate counts.
* PREDICTED         - not simulated (simulate=False) but guaranteed by the theory: no trap contains the
                      relevant components, so an internal repair sequence exists.
* IMPOSSIBLE        - proven impossible WITHOUT an action outside the model: a nonempty trap contains
                      the components the capability needs (every in-arc of the trap lies inside it).
* INSUFFICIENT_INFO - not proven impossible, but the simulation did not reach the capability in every
                      replicate (typically because the needed damage has no functional detector).

Scenario status depends on the reorganization flag: "reorg" means the standby spares may be linked
to the dependency structure (the same budget as in the experiment). Without reorg the trap
verdicts are verdicts for the fixed structure.

No universal percentage scale of functional potential is produced.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import ceil

from hsm_eng.core import (
    MECH_KINDS,
    Params,
    State,
    Topology,
    functional,
    largest_trap,
    run_episode,
    service_up,
)
from hsm_eng.policies import HSMPolicy

CONFIRMED = "CONFIRMED"
PREDICTED = "PREDICTED"
IMPOSSIBLE = "IMPOSSIBLE"
INSUFFICIENT = "INSUFFICIENT_INFO"


@dataclass
class Finding:
    scenario: str
    capability: str
    status: str
    evidence: dict = field(default_factory=dict)


def _replicates(top: Topology, U: set[int], reorg: bool, seeds: int, horizon: int):
    """No new faults, no shocks; stochastic detection and repair; HSM policy."""
    params = Params(fail_scale=0.0, shock_base=0.0)
    pol = HSMPolicy(reorg=reorg)
    return [
        run_episode(top, pol, seed=s, horizon=horizon, params=params, initial_damage=U)
        for s in range(1, seeds + 1)
    ]


def scan(
    top: Topology,
    scenario: str,
    U: set[int],
    reorg: bool = False,
    simulate: bool = True,
    seeds: int = 20,
    horizon: int = 60,
    repair_slots: int = 2,
) -> list[Finding]:
    st = State(damaged=set(U))
    trap = largest_trap(top, st, set(U))
    trap_names = sorted(top.comps[i].name for i in trap)
    bound = ceil(len(U) / max(1, repair_slots))  # every step repairs at most `repair_slots`
    out: list[Finding] = []

    runs = _replicates(top, U, reorg, seeds, horizon) if simulate and U else []

    def sim_status(ok_all: bool) -> str:
        return CONFIRMED if ok_all else INSUFFICIENT

    # capability: service
    if service_up(top, st):
        out.append(Finding(scenario, "service_up", CONFIRMED, {"note": "observed up at t=0"}))
    elif trap:
        out.append(Finding(scenario, "service_up", IMPOSSIBLE, {"trap": trap_names}))
    elif not simulate:
        out.append(Finding(scenario, "service_up", PREDICTED, {"bound_steps": bound}))
    else:
        ok = [not m.outage_starts or len(m.outage_durations) == len(m.outage_starts) for m in runs]
        durations = [m.outage_durations[0] for m in runs if m.outage_durations]
        out.append(
            Finding(
                scenario,
                "service_up",
                sim_status(all(ok)),
                {
                    "bound_steps": bound,
                    "runs": len(runs),
                    "recovered": sum(ok),
                    "first_recovery_steps_min_max": [min(durations), max(durations)]
                    if durations
                    else None,
                },
            )
        )

    # capability: restoration of each damaged data component
    for i in sorted(U):
        comp = top.comps[i]
        if not comp.data:
            continue
        name = f"restore:{comp.name}"
        if i in trap:
            out.append(Finding(scenario, name, IMPOSSIBLE, {"trap": trap_names}))
        elif not simulate:
            out.append(Finding(scenario, name, PREDICTED, {"route": "replica or backup"}))
        else:
            ok = [i not in m.final_damaged for m in runs]
            out.append(
                Finding(scenario, name, sim_status(all(ok)), {"runs": len(runs), "ok": sum(ok)})
            )

    # capability: each mechanism kind (monitor, repair, backup) has at least one functional member
    F0 = functional(top, st)
    for kind in MECH_KINDS:
        members = top.of_kind(kind)
        name = f"mechanism:{kind}"
        if any(i in F0 for i in members):
            out.append(Finding(scenario, name, CONFIRMED, {"note": "present at t=0"}))
        elif members and all(i in trap for i in members):
            # IMPOSSIBLE is a statement about the FIXED structure. When standby reorganization is
            # allowed, a second finding reports what the simulation achieves with it.
            out.append(
                Finding(scenario, name, IMPOSSIBLE, {"trap": trap_names, "structure": "fixed"})
            )
            if reorg and simulate:
                ok = [any(i not in m.final_damaged for i in members) for m in runs]
                out.append(
                    Finding(
                        scenario,
                        f"{name}[with_reorg]",
                        sim_status(all(ok)),
                        {"runs": len(runs), "ok": sum(ok), "structure": "reorganized"},
                    )
                )
        elif not simulate:
            out.append(Finding(scenario, name, PREDICTED, {"members": len(members)}))
        else:
            ok = [any(i not in m.final_damaged for i in members) for m in runs]
            out.append(
                Finding(scenario, name, sim_status(all(ok)), {"runs": len(runs), "ok": sum(ok)})
            )
    return out


def standard_scenarios(top: Topology) -> dict[str, set[int]]:
    n = {c.name: i for i, c in enumerate(top.comps)}
    return {
        "single_server": {n["srv1"]},
        "rack_A_shock": {n["srv1"], n["dbp"], n["st1"], n["net1"]},
        "both_repair_agents": {n["rep1"], n["rep2"]},
        "both_monitors": {n["mon1"], n["mon2"]},
        "primary_db_and_backup": {n["dbp"], n["bak"]},
        "monitors_and_ext": {n["mon1"], n["mon2"], n["ext"]},
    }
