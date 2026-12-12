"""Stage 3 (03.12.2026): topology generators, deterministic snapshot dynamics, exact solver.

All objects are MODELS (see PROTOCOL_stage3, rev R1). Nothing here touches a real system.

Snapshot = deterministic problem: no new failures, detection complete, repair of component i takes
exactly tau_i steps and needs a functional R-input at completion, starts need a functional R- and
D-input (same AND-OR rule as core.eligible). Cost of a snapshot = number of steps with service down.
"""

from __future__ import annotations

import hashlib
import json
import random
from itertools import combinations

from hsm_eng.core import (
    MECH_KINDS,
    KIND_TIER,
    Component,
    State,
    Topology,
    R_eff,
    D_eff,
    kind_margin,
    service_up,
    unblock_score,
)

KIND_SPEC: dict[str, tuple[float, int, bool]] = {
    # kind: (p_fail, tau, data)
    "monitor": (0.002, 2, False),
    "external": (0.001, 4, False),
    "repair": (0.002, 2, False),
    "backup": (0.002, 3, False),
    "server": (0.004, 3, False),
    "db": (0.004, 4, True),
    "storage": (0.004, 4, True),
    "network": (0.004, 2, False),
    "standby": (0.001, 2, False),
}
ORDER = tuple(KIND_SPEC)


def _counts(n: int) -> dict[str, int]:
    if n == 17:  # reference topology counts
        return dict(
            monitor=2,
            external=1,
            repair=2,
            backup=1,
            server=3,
            db=2,
            storage=2,
            network=2,
            standby=2,
        )
    if n < 17:
        raise ValueError("n must be >= 17")
    mon = max(2, round(0.1 * n))
    rep = max(2, round(0.06 * n))
    srv = max(3, round(0.3 * n))
    db = 2 * max(1, round(0.05 * n))
    sto = 2 * max(1, round(0.05 * n))
    net = 2 * max(1, round(0.04 * n))
    c = dict(
        monitor=mon,
        external=1,
        repair=rep,
        backup=1,
        server=srv,
        db=db,
        storage=sto,
        network=net,
        standby=2,
    )
    c["server"] += n - sum(c.values())  # absorb the remainder in servers
    assert c["server"] >= 3
    return c


def gen_topology(family: str, n: int, seed: int) -> Topology:
    """Families: 'G1' layered (reference dependency rules, scaled); 'G2' sparse random kind-valid
    inputs. Every input set respects kinds: repairs take repair peers, data takes its replica,
    detection takes monitors (and external)."""
    c = _counts(n)
    idx: dict[str, list[int]] = {}
    kinds: list[str] = []
    for kind in ORDER:
        idx[kind] = []
        for _ in range(c[kind]):
            idx[kind].append(len(kinds))
            kinds.append(kind)
    N = len(kinds)
    rng = random.Random(seed)
    mon, ext, rep = idx["monitor"], idx["external"], idx["repair"]
    srv, db, sto, net, sb = idx["server"], idx["db"], idx["storage"], idx["network"], idx["standby"]
    R: list[set[int]] = [set() for _ in range(N)]
    D: list[set[int]] = [set() for _ in range(N)]
    replica: list[int | None] = [None] * N
    for pair in (db, sto):
        for a, b in zip(pair[::2], pair[1::2]):
            replica[a], replica[b] = b, a
    peers: dict[int, int] = {}
    for a, b in zip(net[::2], net[1::2]):
        peers[a], peers[b] = b, a
    for i in range(N):
        kind = kinds[i]
        if family == "G1":
            if kind == "monitor":
                R[i] = set(rep)
                D[i] = (set(mon) - {i}) | set(ext)
            elif kind == "repair":
                R[i] = set(rep) - {i}
                D[i] = set(mon)
            elif kind in ("db", "storage"):
                R[i] = set(rep) | {replica[i]}
                D[i] = set(mon)
            elif kind == "network":
                R[i] = set(rep) | {peers[i]}
                D[i] = set(mon)
            else:  # external, backup, server, standby
                R[i] = set(rep)
                D[i] = set(mon)
        elif family == "G2":
            if kind == "monitor":
                pool = (set(mon) - {i}) | set(ext)
                D[i] = set(rng.sample(sorted(pool), min(2, len(pool))))
                R[i] = set(rng.sample(rep, min(2, len(rep))))
            elif kind == "repair":
                others = sorted(set(rep) - {i})
                R[i] = {rng.choice(others)}
                D[i] = set(rng.sample(mon, min(2, len(mon))))
            elif kind in ("db", "storage"):
                R[i] = {replica[i], rng.choice(rep)}
                D[i] = set(rng.sample(mon, min(2, len(mon))))
            elif kind == "network":
                R[i] = {peers[i], rng.choice(rep)}
                D[i] = set(rng.sample(mon, min(2, len(mon))))
            else:
                R[i] = set(rng.sample(rep, min(2, len(rep))))
                D[i] = set(rng.sample(mon, min(2, len(mon))))
        else:
            raise ValueError(family)
    group = [-1] * N
    for k, i in enumerate(srv):
        group[i] = 0 if k == 0 else 1
    for pair in (db, sto, net):
        for k, i in enumerate(pair):
            group[i] = k % 2
    comps = tuple(
        Component(
            name=f"{kinds[i]}{i}",
            kind=kinds[i],
            p_fail=KIND_SPEC[kinds[i]][0],
            tau=KIND_SPEC[kinds[i]][1],
            data=KIND_SPEC[kinds[i]][2],
            group=group[i],
        )
        for i in range(N)
    )
    groups = (
        tuple(i for i in range(N) if group[i] == 0),
        tuple(i for i in range(N) if group[i] == 1),
    )
    top = Topology(
        comps=comps,
        R=tuple(frozenset(x) for x in R),
        D=tuple(frozenset(x) for x in D),
        replica=tuple(replica),
        backup=idx["backup"][0],
        standby=tuple(sb),
        groups=groups,
    )
    validate(top)
    return top


def validate(top: Topology) -> None:
    """Checks the protocol requires before a topology enters any confirmatory block."""
    assert service_up(top, State()), "service must be up when healthy"
    kinds = {c.kind for c in top.comps}
    assert set(MECH_KINDS) <= kinds, "mechanism kinds missing"
    for i in range(top.n):
        assert top.R[i] and top.D[i], f"empty input set at {i}"
        assert i not in top.R[i] or top.comps[i].kind == "repair", f"self-repair at {i}"
        assert i not in top.D[i], f"self-detection at {i}"
        assert all(0 <= j < top.n for j in top.R[i] | top.D[i]), "dangling input"
        if top.comps[i].data:
            assert top.replica[i] is not None, f"data component {i} without replica"


def topology_hash(top: Topology) -> str:
    payload = {
        "kinds": [c.kind for c in top.comps],
        "R": [sorted(r) for r in top.R],
        "D": [sorted(d) for d in top.D],
        "replica": list(top.replica),
        "backup": top.backup,
        "standby": list(top.standby),
        "groups": [list(g) for g in top.groups],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


# ---------- deterministic snapshot dynamics ----------


def _sets(top: Topology) -> tuple[list[frozenset[int]], list[frozenset[int]]]:
    st = State()
    return (
        [frozenset(R_eff(top, st, i)) for i in range(top.n)],
        [frozenset(D_eff(top, st, i)) for i in range(top.n)],
    )


def snapshot_step(
    top: Topology,
    Rs: list[frozenset[int]],
    Ds: list[frozenset[int]],
    D: frozenset[int],
    prog: tuple[tuple[int, int], ...],
    starts: tuple[int, ...],
) -> tuple[int, frozenset[int], tuple[tuple[int, int], ...]]:
    """One deterministic step. Returns (down_this_step, next_damaged, next_prog).

    Order: service is measured on the step's opening state; completions use functional R-inputs of
    the opening state; new starts are appended with remaining = tau."""
    n = top.n
    F = frozenset(range(n)) - D
    st_open = State(damaged=set(D))
    down = 0 if service_up(top, st_open) else 1
    completed: set[int] = set()
    nxt: list[tuple[int, int]] = []
    for i, rem in prog:
        if rem > 1:
            nxt.append((i, rem - 1))
        elif Rs[i] & F:
            completed.add(i)
        else:
            nxt.append((i, 1))  # wait for a functional R-input
    for i in starts:
        nxt.append((i, top.comps[i].tau))
    return down, D - completed, tuple(sorted(nxt))


def eligible_snap(
    Rs: list[frozenset[int]],
    Ds: list[frozenset[int]],
    n: int,
    D: frozenset[int],
    prog: tuple[tuple[int, int], ...],
) -> list[int]:
    F = frozenset(range(n)) - D
    busy = {i for i, _ in prog}
    return [i for i in sorted(D) if i not in busy and (Rs[i] & F) and (Ds[i] & F)]


def exact_min_down(
    top: Topology,
    damaged: frozenset[int],
    slots: int,
    horizon: int,
    allowed: callable | None = None,
) -> tuple[int, int]:
    """Exact minimum total service-down steps over the horizon (dynamic programming over states).

    `allowed(top, D, i)` restricts which eligible components may be started (used to test a pruning
    rule against the true optimum). Returns (optimum, number of memoised states)."""
    Rs, Ds = _sets(top)
    memo: dict[tuple, int] = {}

    def value(D: frozenset[int], prog: tuple, t: int) -> int:
        if t >= horizon:
            return 0
        key = (D, prog, t)
        if key in memo:
            return memo[key]
        elig = eligible_snap(Rs, Ds, top.n, D, prog)
        if allowed is not None:
            elig = [i for i in elig if allowed(top, D, i)]
        free = slots - len(prog)
        best = None
        for r in range(0, min(free, len(elig)) + 1):
            for combo in combinations(elig, r):
                down, D2, prog2 = snapshot_step(top, Rs, Ds, D, prog, combo)
                v = down + value(D2, prog2, t + 1)
                if best is None or v < best:
                    best = v
        memo[key] = best if best is not None else 0
        return memo[key]

    opt = value(damaged, (), 0)
    return opt, len(memo)


def greedy_min_down(
    top: Topology, damaged: frozenset[int], slots: int, horizon: int, key: str
) -> int:
    """Greedy snapshot policy: start the best-ranked eligible components up to free slots.
    key='unblock': most unblocked damaged components first (core.unblock_score);
    key='runbook': fixed tier order (monitors, repairs, backup, DB, storage, servers, network);
    key='mech': mechanism kinds first, then unblock."""
    Rs, Ds = _sets(top)
    D, prog, total = damaged, (), 0
    for t in range(horizon):
        elig = eligible_snap(Rs, Ds, top.n, D, prog)
        st = State(damaged=set(D))
        if key == "unblock":
            elig.sort(key=lambda i: (-unblock_score(top, st, i), i))
        elif key == "runbook":
            elig.sort(key=lambda i: (KIND_TIER[top.comps[i].kind], i))
        elif key == "mech":
            elig.sort(
                key=lambda i: (
                    0 if top.comps[i].kind in MECH_KINDS else 1,
                    -unblock_score(top, st, i),
                    KIND_TIER[top.comps[i].kind],
                    i,
                )
            )
        else:
            raise ValueError(key)
        free = slots - len(prog)
        starts = tuple(elig[: max(0, free)])
        down, D, prog = snapshot_step(top, Rs, Ds, D, prog, starts)
        total += down
    return total


def prune_keep(top: Topology, D: frozenset[int], i: int) -> bool:
    """The stage-2 pruning rule (policies.OptimizerPolicy(prune=True)), restated as a predicate:
    keep a candidate if it unblocks something, is a mechanism kind, or its kind has margin <= 0."""
    st = State(damaged=set(D))
    margin = kind_margin(top, st)
    return (
        unblock_score(top, st, i) > 0
        or top.comps[i].kind in MECH_KINDS
        or margin.get(top.comps[i].kind, 1) <= 0
    )
