"""Functional-role model: units with capability sets, service as a role assignment.

Independent of core.py, structure.py and Topology. See PROTOCOL_stage5_flex.md.

Model
-----
Units u = 0..N-1, capability sets C[u] (subset of kinds 0..K-1).
Requirement r (length K, non-negative ints): r[k] slots of kind k must be filled.
Service is up iff there is an assignment of ALIVE units to slots such that each unit fills a
slot of a kind it has (distinct units, distinct slots).

Exact tests
-----------
- hall_ok: Hall's condition. Assignment exists iff for every set S of kinds
      sum_{k in S} r[k] <= |{alive u : C[u] & S nonempty}|.
  Proof sketch: slots of a kind k form a block of r[k] copies; the bipartite graph is
  alive units vs slots, and Hall's marriage theorem applied to the slot side gives the condition
  over subsets of kinds (slots of the same kind have identical neighbourhoods).
- flow_ok: reference by augmenting paths (Kuhn) on the expanded slot graph. Independent of Hall.

Public API: hall_ok, flow_ok, service_ok, survives_profile, min_breaking_size.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from itertools import combinations
from math import comb

Caps = Sequence[frozenset[int]]


def _alive(N: int, dead: Iterable[int]) -> frozenset[int]:
    return frozenset(range(N)) - frozenset(dead)


def hall_ok(caps: Caps, r: Sequence[int], dead: Iterable[int] = ()) -> bool:
    """Hall-condition test: is there a role assignment of alive units covering requirement r?"""
    N = len(caps)
    K = len(r)
    alive = _alive(N, dead)
    for mask in range(1, 1 << K):
        S = [k for k in range(K) if mask >> k & 1]
        need = sum(r[k] for k in S)
        if need == 0:
            continue
        cover = sum(1 for u in alive if any(k in caps[u] for k in S))
        if need > cover:
            return False
    return True


def flow_ok(caps: Caps, r: Sequence[int], dead: Iterable[int] = ()) -> bool:
    """Reference test by bipartite matching (Kuhn). Slots are expanded per kind."""
    N = len(caps)
    dead_set = set(dead)
    slots: list[int] = []  # kind of each slot
    for k, cnt in enumerate(r):
        slots.extend([k] * cnt)
    if len(slots) > N - len(dead_set):
        return False
    match_unit: dict[int, int] = {}  # unit -> slot index

    def try_slot(s: int, seen: set[int]) -> bool:
        k = slots[s]
        for u in range(N):
            if u in dead_set or u in seen or k not in caps[u]:
                continue
            seen.add(u)
            if u not in match_unit or try_slot(match_unit[u], seen):
                match_unit[u] = s
                return True
        return False

    for s in range(len(slots)):
        if not try_slot(s, set()):
            return False
    return True


def service_ok(caps: Caps, r: Sequence[int], dead: Iterable[int] = ()) -> bool:
    """Service test used by the experiments (Hall). Tests check it against flow_ok."""
    return hall_ok(caps, r, dead)


def survives_profile(caps: Caps, r: Sequence[int], f_max: int | None = None) -> dict[int, float]:
    """S_f: fraction of f-subsets of dead units after which service stays up. Exact enumeration."""
    N = len(caps)
    f_max = N if f_max is None else f_max
    out: dict[int, float] = {}
    for f in range(0, f_max + 1):
        total = comb(N, f)
        ok = sum(1 for X in combinations(range(N), f) if service_ok(caps, r, X))
        out[f] = ok / total
    return out


def min_breaking_size(caps: Caps, r: Sequence[int]) -> int | None:
    """tau: smallest number of dead units that breaks service (None if it never breaks)."""
    N = len(caps)
    for f in range(0, N + 1):
        for X in combinations(range(N), f):
            if not service_ok(caps, r, X):
                return f
    return None
