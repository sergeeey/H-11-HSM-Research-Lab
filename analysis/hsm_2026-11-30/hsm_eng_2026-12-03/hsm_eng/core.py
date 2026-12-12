"""HSM Engineering core: discrete-time simulator of a continuously recording infrastructure (03.12.2026).

Everything here is a MODEL. No real system is touched. Claims derived from this code are
descriptive/predictive about the model (EstimandOps L0), not causal statements about real systems.

Model
-----
* Components with a kind, per-step failure probability p_fail, mean repair duration tau (steps),
  a data flag, and a shock group.
* Repair dependency R[i] (inputs that can repair i) and detection dependency D[i] (inputs that can
  detect i). HSM AND-OR rule: a damaged component i can START repair at step t iff it is known
  (detected), a repair slot is free, and it has a functional R-input and a functional D-input.
  Completion takes a geometric time with mean tau_i and requires a functional R-input at completion.
* External backup: for data components the backup component is an extra R-input. Restoring from the
  backup loses the data written since the last snapshot (RPO). A replica (same-kind data peer)
  restores with zero loss.
* Service is up iff for every kind k the number of functional components of kind k is >= need[k].
* Trap (closed unrecoverable set): nonempty T with, for every i in T, R_eff(i) subset of T or
  D_eff(i) subset of T. The largest trap inside a damage set X is the greatest fixed point of
  T -> {i in T : R_eff(i) subset T or D_eff(i) subset T}. A trap inside the damage set means no
  internal repair sequence exists (proof: every in-arc of T lies inside T).
* Information: a damaged component becomes known with probability 1-(1-q)^k per step, where k is the
  number of functional D-inputs. Policies see only known damage and the structure.
* Common random numbers: all random draws of a step are generated for every step regardless of the
  policy, so two policies on the same seed see the same failures, shocks and detections.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

SERVICE_NEED: dict[str, int] = {"server": 2, "db": 1, "storage": 1, "network": 1}
MECH_KINDS: tuple[str, ...] = ("monitor", "repair", "backup")
KIND_TIER: dict[str, int] = {
    "monitor": 0,
    "repair": 1,
    "backup": 2,
    "db": 3,
    "storage": 4,
    "server": 5,
    "network": 6,
    "standby": 7,
    "external": 8,
}


@dataclass(frozen=True)
class Component:
    name: str
    kind: str
    p_fail: float
    tau: float
    data: bool = False
    group: int = -1


@dataclass(frozen=True)
class Topology:
    comps: tuple[Component, ...]
    R: tuple[frozenset[int], ...]
    D: tuple[frozenset[int], ...]
    replica: tuple[int | None, ...]
    backup: int | None
    standby: tuple[int, ...]
    groups: tuple[tuple[int, ...], ...]
    need: dict[str, int] = field(default_factory=lambda: dict(SERVICE_NEED))

    @property
    def n(self) -> int:
        return len(self.comps)

    def of_kind(self, kind: str) -> list[int]:
        return [i for i, c in enumerate(self.comps) if c.kind == kind]


def build_topology() -> Topology:
    """Reference infrastructure: monitors, external probe, repair agents, backup, servers, DB pair,
    storage pair, network pair, two standby spares. Two shock groups (racks A and B)."""
    spec = [
        # name, kind, p_fail, tau, data, group
        ("mon1", "monitor", 0.002, 2, False, -1),  # 0
        ("mon2", "monitor", 0.002, 2, False, -1),  # 1
        ("ext", "external", 0.001, 4, False, -1),  # 2
        ("rep1", "repair", 0.002, 2, False, -1),  # 3
        ("rep2", "repair", 0.002, 2, False, -1),  # 4
        ("bak", "backup", 0.002, 3, False, -1),  # 5
        ("srv1", "server", 0.004, 3, False, 0),  # 6
        ("srv2", "server", 0.004, 3, False, 1),  # 7
        ("srv3", "server", 0.004, 3, False, 1),  # 8
        ("dbp", "db", 0.004, 4, True, 0),  # 9
        ("dbr", "db", 0.004, 4, True, 1),  # 10
        ("st1", "storage", 0.004, 4, True, 0),  # 11
        ("st2", "storage", 0.004, 4, True, 1),  # 12
        ("net1", "network", 0.004, 2, False, 0),  # 13
        ("net2", "network", 0.004, 2, False, 1),  # 14
        ("sb1", "standby", 0.001, 2, False, -1),  # 15
        ("sb2", "standby", 0.001, 2, False, -1),  # 16
    ]
    comps = tuple(Component(*s) for s in spec)
    R_lists: dict[int, set[int]] = {
        0: {3, 4},
        1: {3, 4},
        2: {3, 4},
        3: {4},
        4: {3},
        5: {3, 4},
        6: {3, 4},
        7: {3, 4},
        8: {3, 4},
        9: {10, 3, 4},
        10: {9, 3, 4},
        11: {12, 3, 4},
        12: {11, 3, 4},
        13: {14, 3, 4},
        14: {13, 3, 4},
        15: {3, 4},
        16: {3, 4},
    }
    D_lists: dict[int, set[int]] = {
        0: {1, 2},
        1: {0, 2},
        2: {0, 1},
        3: {0, 1},
        4: {0, 1},
        5: {0, 1},
    }
    for i in range(6, 17):
        D_lists[i] = {0, 1}
    replica_map = {9: 10, 10: 9, 11: 12, 12: 11}
    replica = tuple(replica_map.get(i) for i in range(len(comps)))
    groups = (
        tuple(i for i, c in enumerate(comps) if c.group == 0),
        tuple(i for i, c in enumerate(comps) if c.group == 1),
    )
    return Topology(
        comps=comps,
        R=tuple(frozenset(R_lists[i]) for i in range(len(comps))),
        D=tuple(frozenset(D_lists[i]) for i in range(len(comps))),
        replica=replica,
        backup=5,
        standby=(15, 16),
        groups=groups,
    )


@dataclass
class Draws:
    fail: list[float]
    det: list[float]
    rep: list[float]
    shock: list[float]


def draw(top: Topology, rng: random.Random) -> Draws:
    """Fixed number of uniforms per step, independent of any policy decision."""
    n = top.n
    return Draws(
        fail=[rng.random() for _ in range(n)],
        det=[rng.random() for _ in range(n)],
        rep=[rng.random() for _ in range(n)],
        shock=[rng.random() for _ in range(len(top.groups))],
    )


@dataclass
class Params:
    detect_q: float = 0.6
    repair_slots: int = 2
    link_budget: int = 2
    link_cost: float = 3.0
    snap_period: int = 20
    fail_scale: float = 1.0
    shock_base: float = 0.003
    shock_boost: float = 3.0
    shock_memory: int = 10
    kind_scale: dict = field(default_factory=dict)


@dataclass
class State:
    t: int = 0
    damaged: set[int] = field(default_factory=set)
    known: set[int] = field(default_factory=set)
    inprog: dict[int, int] = field(default_factory=dict)
    extraR: dict[int, set[int]] = field(default_factory=dict)
    extraD: dict[int, set[int]] = field(default_factory=dict)
    used_standby: set[int] = field(default_factory=set)
    last_snap: int = 0
    last_shock_t: int = -(10**9)
    outage_start: int | None = None
    links_used: int = 0
    prev_trap: bool = False
    prev_margin0: bool = False


@dataclass
class Metrics:
    downtime: int = 0
    outage_starts: list[int] = field(default_factory=list)
    outage_durations: list[int] = field(default_factory=list)
    data_loss_steps: int = 0
    rpo_max: int = 0
    backup_restores: int = 0
    data_lost_events: int = 0
    trap_steps: int = 0
    trap_first: int | None = None
    mech_steps: int = 0
    repairs: int = 0
    blocked: int = 0
    links: int = 0
    shocks: int = 0
    warnings: list[int] = field(default_factory=list)
    final_damaged: set[int] = field(default_factory=set)
    steps: int = 0
    compute_s: float = 0.0
    plan_steps: int = 0  # rollout steps spent by planning policies (search cost)
    trap_onsets: list[int] = field(default_factory=list)  # steps where a trap appears
    margin0_onsets: list[int] = field(default_factory=list)  # steps where a kind's margin hits 0

    def cost(self, link_cost: float) -> float:
        return float(self.repairs) + 2.0 * self.backup_restores + link_cost * self.links


# ---------- structural helpers (pure functions of topology and state) ----------


def functional(top: Topology, st: State) -> set[int]:
    return set(range(top.n)) - st.damaged


def R_eff(top: Topology, st: State, i: int) -> set[int]:
    out = set(top.R[i]) | st.extraR.get(i, set())
    if top.comps[i].data and top.backup is not None:
        out.add(top.backup)
    return out


def D_eff(top: Topology, st: State, i: int) -> set[int]:
    return set(top.D[i]) | st.extraD.get(i, set())


def eligible(top: Topology, st: State, i: int) -> bool:
    if i not in st.damaged or i in st.inprog:
        return False
    F = functional(top, st)
    return bool(R_eff(top, st, i) & F) and bool(D_eff(top, st, i) & F)


def largest_trap(top: Topology, st: State, X: set[int]) -> set[int]:
    T = set(X)
    changed = True
    while changed:
        changed = False
        for i in list(T):
            if not (R_eff(top, st, i) <= T or D_eff(top, st, i) <= T):
                T.discard(i)
                changed = True
    return T


def future_recoverability(top: Topology, st: State) -> float:
    """Index R1: fraction of functional components whose single additional failure does NOT create
    a trap in the current damage set. Structural only (no simulation); 1.0 means no one-failure
    trap risk, 0.0 means every functional component is a one-failure trap risk."""
    F = functional(top, st)
    if not F:
        return 0.0
    X = set(st.damaged)
    safe = sum(1 for f in F if not largest_trap(top, st, X | {f}))
    return safe / len(F)


def service_up(top: Topology, st: State) -> bool:
    F = functional(top, st)
    for kind, need in top.need.items():
        if sum(1 for i in top.of_kind(kind) if i in F) < need:
            return False
    return True


def kind_margin(top: Topology, st: State) -> dict[str, int]:
    F = functional(top, st)
    return {
        kind: sum(1 for i in top.of_kind(kind) if i in F) - need for kind, need in top.need.items()
    }


def unblock_score(top: Topology, st: State, i: int) -> int:
    """Number of damaged components that would gain an input if i were repaired."""
    score = 0
    for j in st.damaged:
        if j == i:
            continue
        if i in R_eff(top, st, j) or i in D_eff(top, st, j):
            score += 1
    return score


# ---------- dynamics ----------


def detect(top: Topology, st: State, u: Draws, q: float) -> None:
    F = functional(top, st)
    for i in sorted(st.damaged - st.known):
        k = len(D_eff(top, st, i) & F)
        if k == 0:
            continue
        p = 1.0 - (1.0 - q) ** k
        if u.det[i] < p:
            st.known.add(i)


def apply_actions(
    top: Topology, st: State, actions: list[tuple], params: Params, m: Metrics
) -> None:
    free = params.repair_slots - len(st.inprog)
    for act in actions:
        if act[0] == "start":
            i = act[1]
            if free > 0 and eligible(top, st, i):
                st.inprog[i] = st.t
                free -= 1
                m.repairs += 1
            else:
                m.blocked += 1
        elif act[0] == "link":
            _, i, s, role = act
            if st.links_used >= params.link_budget:
                continue
            F = functional(top, st)
            if s not in F or s in st.used_standby or s not in top.standby or i not in st.damaged:
                continue
            if role == "R":
                st.extraR.setdefault(i, set()).add(s)
            else:
                st.extraD.setdefault(i, set()).add(s)
            st.used_standby.add(s)
            st.links_used += 1
            m.links += 1


def advance(top: Topology, st: State, u: Draws, params: Params, m: Metrics) -> None:
    t = st.t
    # 1. snapshot of data (backup must be functional)
    if top.backup is not None and top.backup not in st.damaged and t % params.snap_period == 0:
        st.last_snap = t
    # 2. completions
    for i in list(st.inprog):
        tau = top.comps[i].tau
        if u.rep[i] < 1.0 / tau and (R_eff(top, st, i) & functional(top, st)):
            st.damaged.discard(i)
            st.known.discard(i)
            del st.inprog[i]
            if top.comps[i].data:
                rep = top.replica[i]
                if rep is not None and rep not in st.damaged:
                    pass  # replica copy, zero loss
                elif (
                    top.backup is not None
                    and top.backup not in st.damaged
                    and top.backup in R_eff(top, st, i)
                ):
                    loss = t - st.last_snap
                    m.backup_restores += 1
                    m.data_loss_steps += loss
                    m.rpo_max = max(m.rpo_max, loss)
                else:
                    m.data_lost_events += 1
    # 3. failures and correlated shocks (sequential: rate boosted after a recent shock)
    for i in range(top.n):
        if i not in st.damaged and u.fail[i] < top.comps[
            i
        ].p_fail * params.fail_scale * params.kind_scale.get(top.comps[i].kind, 1.0):
            st.damaged.add(i)
    boost = params.shock_boost if t - st.last_shock_t <= params.shock_memory else 1.0
    for g, members in enumerate(top.groups):
        if u.shock[g] < params.shock_base * boost:
            m.shocks += 1
            st.last_shock_t = t
            for j in members:
                st.damaged.add(j)
    # 4. structural trap check and service accounting
    X = set(st.damaged)
    trap_now = bool(largest_trap(top, st, X))
    if trap_now:
        m.trap_steps += 1
        if m.trap_first is None:
            m.trap_first = t
    if trap_now and not st.prev_trap:
        m.trap_onsets.append(t)
    st.prev_trap = trap_now
    margin0_now = service_up(top, st) and min(kind_margin(top, st).values()) == 0
    if margin0_now and not st.prev_margin0:
        m.margin0_onsets.append(t)
    st.prev_margin0 = margin0_now
    up = service_up(top, st)
    if not up:
        m.downtime += 1
        if st.outage_start is None:
            st.outage_start = t
            m.outage_starts.append(t)
    elif st.outage_start is not None:
        m.outage_durations.append(t - st.outage_start)
        st.outage_start = None
    F = functional(top, st)
    if all(any(i in F for i in top.of_kind(k)) for k in MECH_KINDS):
        m.mech_steps += 1
    m.steps += 1
    st.t += 1


def clone_state(st: State) -> State:
    return State(
        t=st.t,
        damaged=set(st.damaged),
        known=set(st.known),
        inprog=dict(st.inprog),
        extraR={k: set(v) for k, v in st.extraR.items()},
        extraD={k: set(v) for k, v in st.extraD.items()},
        used_standby=set(st.used_standby),
        last_snap=st.last_snap,
        last_shock_t=st.last_shock_t,
        outage_start=st.outage_start,
        links_used=st.links_used,
    )


@dataclass
class View:
    top: Topology
    st: State
    params: Params


def run_episode(
    top: Topology,
    policy,
    seed: int,
    horizon: int,
    params: Params,
    initial_damage: set[int] | None = None,
) -> Metrics:
    """One replicate. The random stream is consumed identically for every policy."""
    import time

    rng = random.Random(seed)
    st = State()
    if initial_damage:
        st.damaged = set(initial_damage)
    m = Metrics()
    for _ in range(horizon):
        u = draw(top, rng)
        detect(top, st, u, params.detect_q)
        t0 = time.perf_counter()
        actions, warn = policy.decide(View(top, st, params), m)
        m.compute_s += time.perf_counter() - t0
        if warn:
            m.warnings.append(st.t)
        apply_actions(top, st, actions, params, m)
        advance(top, st, u, params, m)
    m.final_damaged = set(st.damaged)
    return m
