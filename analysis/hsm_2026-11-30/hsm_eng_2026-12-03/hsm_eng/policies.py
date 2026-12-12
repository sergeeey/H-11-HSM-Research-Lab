"""Recovery policies compared on the same simulator (03.12.2026).

All policies see the same information: known (detected) damage, the dependency structure, the
repair-slot count and the remaining link budget. They do NOT see undetected damage or future draws.

* RunbookPolicy       - standard regimen: fixed tier order (monitors, repair agents, backup, DB,
                        storage, servers, network), FIFO inside a tier. No reorganization.
* OptimizerPolicy     - strong traditional baseline: one-step policy improvement with rollouts of the
                        runbook under the true model (a perfect-model planner). Optional reorg.
* HSMPolicy           - functional-potential controller: mechanism preservation first, then repairs
                        that unblock the most damaged components (breaks traps), warnings from the
                        one-failure-to-trap test, and optional reorganization (standby links) that
                        gives an ineligible damaged component a functional input.
"""

from __future__ import annotations

import random

from hsm_eng.core import (
    KIND_TIER,
    MECH_KINDS,
    Metrics,
    Params,
    Topology,
    View,
    advance,
    apply_actions,
    clone_state,
    detect,
    eligible,
    functional,
    kind_margin,
    largest_trap,
    service_up,
    unblock_score,
    draw,
    future_recoverability,
)


def _tier(top: Topology, i: int) -> int:
    return KIND_TIER[top.comps[i].kind]


def runbook_order(view: View) -> list[int]:
    top, st = view.top, view.st
    cands = [i for i in sorted(st.known) if eligible(top, st, i)]
    return sorted(cands, key=lambda i: (_tier(top, i), i))


def hsm_order(view: View) -> list[int]:
    """HSM priority: mechanism components first, then the repair that unblocks the most damaged
    components (the generalisation of breaking a trap), then tier, then index."""
    top, st = view.top, view.st
    cands = [i for i in sorted(st.known) if eligible(top, st, i)]

    def key(i: int) -> tuple:
        mech = 0 if top.comps[i].kind in MECH_KINDS else 1
        return (mech, -unblock_score(top, st, i), _tier(top, i), i)

    return sorted(cands, key=key)


def reorg_actions(view: View, role_ok: bool = True) -> list[tuple]:
    """Give an ineligible known-damaged component a functional input from a standby spare.

    Only the missing input type is linked (R if no functional repair-input, D if no functional
    detection-input). The engine enforces the link budget and standby availability."""
    top, st, params = view.top, view.st, view.params
    if not role_ok or st.links_used >= params.link_budget:
        return []
    F = functional(top, st)
    spares = [s for s in top.standby if s in F and s not in st.used_standby]
    out: list[tuple] = []
    from hsm_eng.core import D_eff, R_eff

    for i in sorted(st.known):
        if i in st.inprog or not spares:
            continue
        if not (R_eff(top, st, i) & F):
            out.append(("link", i, spares.pop(0), "R"))
        elif not (D_eff(top, st, i) & F):
            out.append(("link", i, spares.pop(0), "D"))
        if len(out) >= params.link_budget - st.links_used:
            break
    return out


def trap_risk(top: Topology, st, params: Params) -> bool:
    """True if a single additional failure of a functional component would make the damage set
    contain a trap (one-failure-to-trap test)."""
    X = set(st.damaged)
    F = functional(top, st)
    for j in F:
        if largest_trap(top, st, X | {j}):
            return True
    return False


class RunbookPolicy:
    """Standard regimen. With reorg=True it additionally uses the standby spares through the same
    reorganization rule as HSM (a 'hot spare' control), so the reorganization effect can be
    separated from the HSM ordering and planning."""

    def __init__(self, reorg: bool = False) -> None:
        self.reorg = reorg
        self.name = "runbook_reorg" if reorg else "runbook"

    def decide(self, view: View, m: Metrics) -> tuple[list[tuple], bool]:
        top, st = view.top, view.st
        acts = [("start", i) for i in runbook_order(view)]
        if self.reorg:
            acts = reorg_actions(view) + acts
        warn = service_up(top, st) and min(kind_margin(top, st).values()) == 0
        return acts, warn


class HSMPolicy:
    name = "hsm"

    def __init__(self, reorg: bool = True) -> None:
        self.reorg = reorg
        self.name = "hsm" if reorg else "hsm_noreorg"

    def decide(self, view: View, m: Metrics) -> tuple[list[tuple], bool]:
        top, st = view.top, view.st
        cands = hsm_order(view)
        acts: list[tuple] = [("start", i) for i in cands]
        if self.reorg:
            acts = reorg_actions(view) + acts
        warn = trap_risk(top, st, view.params) if service_up(top, st) else True
        return acts, warn


class OptimizerPolicy:
    """Rollout-based one-step policy improvement over the runbook, under the true model."""

    def __init__(
        self,
        reorg: bool = False,
        k: int = 4,
        rollouts: int = 6,
        horizon: int = 4,
        ordering: str = "runbook",
        prune: bool = False,
        r1_weight: float = 0.0,
    ) -> None:
        self.reorg = reorg
        self.k = k
        self.rollouts = rollouts
        self.horizon = horizon
        self.ordering = ordering
        self.prune = prune
        self.r1_weight = r1_weight
        if ordering == "hsm":
            self.name = "optimizer_hsm_order_reorg" if reorg else "optimizer_hsm_order"
        elif prune or r1_weight:
            base = "optimizer_reorg" if reorg else "optimizer"
            tags = ("_pruned" if prune else "") + (f"_r1" if r1_weight else "")
            self.name = base + tags
        else:
            self.name = "optimizer_reorg" if reorg else "optimizer"
        self.base = RunbookPolicy()

    def _rollout_value(self, view: View, first: list[tuple], rng: random.Random) -> float:
        top, params = view.top, view.params
        st = clone_state(view.st)
        m = Metrics()
        total = 0.0
        for h in range(self.horizon):
            u = draw(top, rng)
            detect(top, st, u, params.detect_q)
            acts = first if h == 0 else self.base.decide(View(top, st, params), m)[0]
            apply_actions(top, st, acts, params, m)
            advance(top, st, u, params, m)
            if not service_up(top, st):
                total -= 1.0
            if largest_trap(top, st, set(st.damaged)):
                total -= 2.0
        return total

    def decide(self, view: View, m: Metrics) -> tuple[list[tuple], bool]:
        top, st = view.top, view.st
        order = hsm_order(view) if self.ordering == "hsm" else runbook_order(view)
        if self.prune:
            # Structural pruning (protocol Q1): drop a candidate whose repair changes neither the
            # unblocked set nor a deficient service kind. Such a repair cannot alter the
            # structural reachability that the rollouts would otherwise have to explore.
            margin = kind_margin(top, st)
            order = [
                i
                for i in order
                if unblock_score(top, st, i) > 0
                or top.comps[i].kind in MECH_KINDS
                or margin.get(top.comps[i].kind, 1) <= 0
            ]
        base_acts = [("start", i) for i in order]
        cands = [a[1] for a in base_acts[: self.k]]
        reorg = reorg_actions(view) if self.reorg else []
        if not cands:
            return reorg, not service_up(top, st)
        m.plan_steps += len(cands) * self.rollouts * self.horizon
        # WHY: a deterministic rollout seed (not hash(), whose tuple value is not guaranteed stable
        # across Python builds) keeps the optimizer reproducible for the same state.
        seed = (st.t * 1_000_003 + sum((i + 1) * 7919 for i in st.damaged)) & 0xFFFFFFFF
        rng = random.Random(seed)
        best_c, best_v = None, -1e18
        for c in cands:
            others = [("start", j) for j in cands if j != c]
            first = [("start", c)] + others
            v = sum(self._rollout_value(view, first, rng) for _ in range(self.rollouts))
            if self.r1_weight:
                # future-recoverability bonus of the state reached by repairing c (protocol Q3)
                nxt = clone_state(st)
                nxt.damaged.discard(c)
                v += self.rollouts * self.r1_weight * future_recoverability(top, nxt)
            if v > best_v:
                best_c, best_v = c, v
        ordered = [("start", best_c)] + [("start", j) for j in cands if j != best_c]
        ordered += [a for a in base_acts if a[1] not in cands]
        mean_v = best_v / self.rollouts
        return reorg + ordered, mean_v < 0.0
