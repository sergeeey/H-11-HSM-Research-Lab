"""Stage 5, protocol A4 sections 3-4: exhaustive check of design-independent bounds.

For K in {2,3}, uniform requirement r in {1,2}, N <= 6, enumerate EVERY design whose units have
non-empty capability sets (all ordered tuples). For each design compute
  tau = flex.min_breaking_size (exact),  E = sum |C(u)|,  N.
Checked:
  (a) N >= tau + K*r - 1          (bound from S = all kinds)
  (b) E >= K*(tau + r - 1)        (bound from summing single-kind complements)
  (c) which (N, tau, E) are attained, and the minimum cost C = rho*N + E per tau
  (d) closed forms for the standard designs against brute force
  (e) H1 design: r specialists per kind + (tau-1) universal units attains (a) and (b) at once

Run: python stage5_exhaustive.py  -> results_stage5/exhaustive_frontier.json
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

from hsm_eng.flex import min_breaking_size

OUT = Path("results_stage5")
OUT.mkdir(exist_ok=True)
RHO = [0.1, 1.0, 10.0]


def nonempty_subsets(K: int) -> list[frozenset[int]]:
    subs = []
    for mask in range(1, 1 << K):
        subs.append(frozenset(k for k in range(K) if mask >> k & 1))
    return subs


def enumerate_designs(K: int, r: int) -> dict:
    """Return, per (N, tau): min E and the count of designs; plus bound violations."""
    subs = nonempty_subsets(K)
    req = [r] * K
    best: dict[tuple[int, int], int] = {}  # (N, tau) -> min E
    count: dict[tuple[int, int], int] = {}
    viol_a: list[str] = []
    viol_b: list[str] = []
    for N in range(1, 7):
        for caps_tuple in itertools.product(subs, repeat=N):
            caps = list(caps_tuple)
            tau = min_breaking_size(caps, req)
            if tau is None:
                continue
            E = sum(len(c) for c in caps)
            key = (N, tau)
            count[key] = count.get(key, 0) + 1
            if key not in best or E < best[key]:
                best[key] = E
            # WHY: the bounds assume service is up with no damage, i.e. tau >= 1.
            # Designs with tau == 0 are outside the domain and are reported separately.
            if tau == 0:
                continue
            if N < tau + K * r - 1:
                viol_a.append(f"N={N} tau={tau} caps={caps}")
            if E < K * (tau + r - 1):
                viol_b.append(f"N={N} tau={tau} E={E} caps={caps}")
    return {
        "best_E": {f"N{n}_tau{t}": e for (n, t), e in sorted(best.items())},
        "designs_with_tau": {f"N{n}_tau{t}": c for (n, t), c in sorted(count.items())},
        "violations_a": viol_a,
        "violations_b": viol_b,
        "_best": best,
    }


def min_cost_frontier(
    best: dict[tuple[int, int], int], rho: float
) -> dict[int, tuple[float, int, int]]:
    """For each tau, minimal C = rho*N + E over attained (N, tau) pairs with that tau."""
    out: dict[int, tuple[float, int, int]] = {}
    for (N, tau), E in best.items():
        c = rho * N + E
        if tau not in out or c < out[tau][0]:
            out[tau] = (c, N, E)
    return out


def standard_designs(K: int, r: int) -> dict[str, list[frozenset[int]]]:
    m = r + 1
    spec = [frozenset({k}) for k in range(K) for _ in range(m)]
    full = [frozenset(range(K)) for _ in range(K * m)]
    designs = {"spec": spec, "full": full}
    if K >= 2:
        chain = []
        for j in range(K):
            for _ in range(m):
                chain.append(frozenset({j, (j + 1) % K}))
        designs["chain"] = chain
    return designs


def closed_form_tau(K: int, r: int) -> dict[str, int]:
    m = r + 1
    out = {"spec": 2, "full": K + 1}
    if K >= 2:
        out["chain"] = min(m + 2, K + 1)
    return out


def h1_design(K: int, r: int, U: int) -> list[frozenset[int]]:
    """Specialists: r per kind. Shared reserve: U universal units."""
    caps = [frozenset({k}) for k in range(K) for _ in range(r)]
    caps += [frozenset(range(K)) for _ in range(U)]
    return caps


def main() -> None:
    result: dict = {"grid": [], "rho": RHO}
    for K in (2, 3):
        for r in (1, 2):
            key = f"K{K}_r{r}"
            enum = enumerate_designs(K, r)
            best = enum.pop("_best")
            # minimal E per tau over all N, and the bound
            per_tau_E = {}
            for (N, tau), E in best.items():
                per_tau_E[tau] = min(per_tau_E.get(tau, 10**9), E)
            bound_E = {t: K * (t + r - 1) for t in per_tau_E}
            bound_N = {t: t + K * r - 1 for t in per_tau_E}
            attains_E = {t: per_tau_E[t] == bound_E[t] for t in per_tau_E}
            min_N = {}
            for N, tau in best:
                min_N[tau] = min(min_N.get(tau, 10**9), N)
            attains_N = {t: min_N[t] == bound_N[t] for t in min_N}
            # closed forms vs brute force on standard designs with N = K(r+1) <= 6
            closed = {}
            if K * (r + 1) <= 6:
                cf = closed_form_tau(K, r)
                for name, caps in standard_designs(K, r).items():
                    brute = min_breaking_size(caps, [r] * K)
                    closed[name] = {"closed": cf[name], "brute": brute, "match": cf[name] == brute}
                for w in range(1, K + 1):
                    m = r + 1
                    caps = []
                    for j in range(K):
                        for _ in range(m):
                            caps.append(frozenset((j + i) % K for i in range(w)))
                    brute = min_breaking_size(caps, [r] * K)
                    pred = min(m * (w - 1) + 2, K + 1)
                    closed[f"window_c{w}"] = {
                        "closed": pred,
                        "brute": brute,
                        "match": pred == brute,
                    }
            # H1 design: specialists + U universal units
            h1 = {}
            for U in range(0, 4):
                caps = h1_design(K, r, U)
                N = len(caps)
                if N > 6:
                    continue
                tau = min_breaking_size(caps, [r] * K)
                E = sum(len(c) for c in caps)
                h1[f"U{U}"] = {
                    "N": N,
                    "E": E,
                    "tau": tau,
                    "meets_bound_N": N == tau + K * r - 1,
                    "meets_bound_E": E == K * (tau + r - 1),
                }
            result["grid"].append(
                {
                    "key": key,
                    "K": K,
                    "r": r,
                    "min_E_per_tau": per_tau_E,
                    "bound_E_per_tau": bound_E,
                    "attains_E_bound": attains_E,
                    "min_N_per_tau": min_N,
                    "bound_N_per_tau": bound_N,
                    "attains_N_bound": attains_N,
                    "violations_a": enum["violations_a"],
                    "violations_b": enum["violations_b"],
                    "closed_forms": closed,
                    "h1": h1,
                    "designs_with_tau": enum["designs_with_tau"],
                }
            )
            print(key, "E per tau:", per_tau_E, "bound:", bound_E, "attains:", attains_E)
            print(key, "N per tau:", min_N, "bound:", bound_N, "attains:", attains_N)
            print(key, "viol a:", len(enum["violations_a"]), "viol b:", len(enum["violations_b"]))
            print(key, "closed vs brute:", {k: v["match"] for k, v in closed.items()})
            print(key, "H1:", h1)
            for rho in RHO:
                fr = min_cost_frontier(best, rho)
                print(
                    key,
                    f"rho={rho} min C per tau:",
                    {t: (round(c, 3), N, E) for t, (c, N, E) in sorted(fr.items())},
                )
    (OUT / "exhaustive_frontier.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
