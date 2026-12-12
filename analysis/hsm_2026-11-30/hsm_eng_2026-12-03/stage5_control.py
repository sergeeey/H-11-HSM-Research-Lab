"""Stage 5, protocol A5: controlled comparison of organisation vs resources (exact DP).

Roles: kind 0, kind 1 (service), R = 2 (repair). A unit's capability set `caps[u]` is a subset of {0,1,2}.

State at step t: (alive bitmask, prev) where prev[u] in {-1 (no role yet), 0, 1, 2}.
Per step, every alive unit takes one action:
  serve k      -- counts towards service slots of kind k (only if its role is k)
  repair       -- role R; a repairer repairs at most one dead unit (distinct targets); not serving
  idle         -- no service, role kept
  switch to k' -- (adaptive only) role changes; the unit is inactive this step (switch cost = 1 step)
Fixed policy: a unit's role is fixed at its first commitment (its first non-idle action); no switch.
Failures: each alive unit fails independently with probability p after the action.

Objective: P(r, T) = max over policies of Pr(service satisfies r at every step t = 0..T).
Computed exactly by backward dynamic programming over reachable states.

Run: python stage5_control.py -> results_stage5/control_A5.json
"""

from __future__ import annotations

import itertools
import json
from functools import lru_cache
from pathlib import Path

from hsm_eng.flex import hall_ok, survives_profile

R = 2
OUT = Path("results_stage5")
OUT.mkdir(exist_ok=True)

GRAPHS: dict[str, list[frozenset[int]]] = {
    "G_spec": [
        frozenset({0}),
        frozenset({0}),
        frozenset({1}),
        frozenset({1}),
        frozenset({R}),
        frozenset({R}),
    ],
    "G_hyb": [
        frozenset({0, R}),
        frozenset({1, R}),
        frozenset({0}),
        frozenset({1}),
        frozenset({0, 1}),
        frozenset({0, 1}),
    ],
    "G_hyb2": [
        frozenset({0, R}),
        frozenset({1, R}),
        frozenset({0, R}),
        frozenset({1, R}),
        frozenset({0}),
        frozenset({1}),
    ],
    "G_univ": [frozenset({0, 1, R})] * 6,
}

DEMANDS = [(1, 0), (0, 1), (1, 1), (2, 0), (0, 2), (2, 1), (1, 2), (2, 2)]


def unit_options(
    u: int, prev_u: int, caps: list[frozenset[int]], switch: bool
) -> list[tuple[str, int, int]]:
    """Return options as (kind, serve_kind, new_prev): kind in {'serve','repair','idle'}."""
    opts: list[tuple[str, int, int]] = []
    if prev_u == -1:
        # free commitment: pick any role of the unit (no penalty)
        for c in caps[u]:
            if c == R:
                opts.append(("repair", R, R))
            else:
                opts.append(("serve", c, c))
        opts.append(("idle", -1, -1))
        return opts
    if prev_u == R:
        opts.append(("repair", R, R))
    else:
        opts.append(("serve", prev_u, prev_u))
    opts.append(("idle", prev_u, prev_u))
    if switch:
        for c in caps[u]:
            if c != prev_u:
                opts.append(("idle", c, c))  # switch: inactive this step, new role kept
    return opts


def solve(
    caps: list[frozenset[int]],
    r: tuple[int, int],
    p: float,
    T: int,
    switch: bool,
) -> float:
    N = len(caps)
    full = (1 << N) - 1

    @lru_cache(maxsize=None)
    def V(t: int, alive: int, prev: tuple[int, ...]) -> float:
        if t > T:
            return 1.0
        alive_units = [u for u in range(N) if alive >> u & 1]
        dead_units = [u for u in range(N) if not alive >> u & 1]
        option_lists = [unit_options(u, prev[u], caps, switch) for u in alive_units]
        # WHY: many action combinations lead to the same (alive, roles) outcome; dedupe before expectation
        outcomes: set[tuple[int, tuple[int, ...]]] = set()
        for combo in itertools.product(*option_lists) if alive_units else [()]:
            serve = [0, 0]
            repairers = []
            new_prev = list(prev)
            for u, (kind, sk, npv) in zip(alive_units, combo):
                if kind == "serve":
                    serve[sk] += 1
                elif kind == "repair":
                    repairers.append(u)
                new_prev[u] = npv
            if serve[0] < r[0] or serve[1] < r[1]:
                continue  # service fails at this step: not allowed (every-step criterion)
            for targets in _target_assignments(repairers, dead_units):
                nxt_alive = alive
                for d in targets:
                    if d is not None:
                        nxt_alive |= 1 << d
                outcomes.add((nxt_alive, tuple(new_prev)))
        best = 0.0
        for nxt_alive, nxt_prev in outcomes:
            val = _expect_failures(t, nxt_alive, nxt_prev, p, N)
            if val > best:
                best = val
        return best

    def _expect_failures(t: int, alive: int, prev: tuple[int, ...], p: float, N: int) -> float:
        units = [u for u in range(N) if alive >> u & 1]
        total = 0.0
        for k in range(len(units) + 1):
            for failing in itertools.combinations(units, k):
                prob = 1.0
                fail_mask = 0
                for u in units:
                    if u in failing:
                        prob *= p
                        fail_mask |= 1 << u
                    else:
                        prob *= 1 - p
                if prob == 0.0:
                    continue
                total += prob * V(t + 1, alive & ~fail_mask, prev)
        return total

    def _target_assignments(repairers: list[int], dead: list[int]):
        # every repairer chooses one dead unit or none; targets distinct
        choices = [dead + [None] for _ in repairers]
        seen = set()
        for pick in itertools.product(*choices) if repairers else [()]:
            real = [x for x in pick if x is not None]
            if len(real) != len(set(real)):
                continue
            key = tuple(pick)
            if key in seen:
                continue
            seen.add(key)
            yield list(pick)

    # initial prev: nobody committed yet
    return V(0, full, tuple([-1] * N))


def feasible_at_full(caps: list[frozenset[int]], r: tuple[int, int]) -> bool:
    return hall_ok(caps, list(r), ())


def main() -> None:
    results: dict = {"graphs": {}, "controls": {}, "params": {}}
    configs = []
    for gname, caps in GRAPHS.items():
        for switch in (False, True):
            for p in (0.1, 0.3):
                for T in (2, 3):
                    configs.append((gname, caps, switch, p, T))
    controls_ok = True
    # C0: p = 0 -> all feasible demands satisfied with probability 1 for every architecture/policy
    for gname, caps in GRAPHS.items():
        for switch in (False, True):
            for r in DEMANDS:
                if not feasible_at_full(caps, r):
                    continue
                v = solve(caps, r, 0.0, 2, switch)
                if abs(v - 1.0) > 1e-12:
                    controls_ok = False
                    print("C0 FAIL", gname, switch, r, v)
    # C1: T = 0 equals feasibility at full alive set
    for gname, caps in GRAPHS.items():
        for r in DEMANDS:
            v = solve(caps, r, 0.3, 0, False)
            expected = 1.0 if feasible_at_full(caps, r) else 0.0
            if abs(v - expected) > 1e-12:
                controls_ok = False
                print("C1 FAIL", gname, r, v, expected)
    # C2: no repairers (no R kind), T = 1: DP must equal the brute-force two-step probability
    #     sum over failure sets X after step 0 of P(X) * [service ok on alive set after X].
    caps_nr = [frozenset({0}), frozenset({0}), frozenset({1}), frozenset({1})]
    p_c2 = 0.3
    for r in [(1, 1), (2, 1), (1, 2), (2, 2)]:
        dp = solve(caps_nr, r, p_c2, 1, False)
        N = len(caps_nr)
        brute = 0.0
        for k in range(N + 1):
            for X in itertools.combinations(range(N), k):
                prob = p_c2 ** len(X) * (1 - p_c2) ** (N - len(X))
                if hall_ok(caps_nr, list(r), X):
                    brute += prob
        if abs(dp - brute) > 1e-9:
            controls_ok = False
            print("C2 FAIL", r, dp, brute)
    results["controls"]["C2_checked"] = True
    results["controls"]["C0_C1_passed"] = controls_ok
    print("controls passed:", controls_ok)

    for gname, caps, switch, p, T in configs:
        key = f"{gname}|{'adaptive' if switch else 'fixed'}|p{p}|T{T}"
        row = {}
        for r in DEMANDS:
            if not feasible_at_full(caps, r):
                row[str(r)] = None
                continue
            row[str(r)] = round(solve(caps, r, p, T, switch), 6)
        results["graphs"][key] = row
        F = sorted(r for r, v in row.items() if v is not None and v >= 0.8)
        print(key, "F:", F)
    (OUT / "control_A5.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
