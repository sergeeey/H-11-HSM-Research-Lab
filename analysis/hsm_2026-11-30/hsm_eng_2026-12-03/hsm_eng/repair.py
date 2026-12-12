"""Repair dynamics for role-based organizations (exploratory, protocol A3).

Model: units with capability sets over kinds 0..K-1 (service) and kind K (repair).
Each step, every live repairer (unit with kind K) repairs at most one dead unit, optimally chosen.
Repairers never leave the alive set; repairs do not compete with service slots (simplification,
recorded in PROTOCOL_stage5_flex.md section 7b).

Exact metrics by breadth-first search over alive sets:
  t_svc  -- minimum steps until the service requirement r (Hall, flex.hall_ok) is satisfied
  t_full -- minimum steps until all units are alive (None if unreachable)
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Sequence
from itertools import combinations

from hsm_eng.flex import hall_ok


def _search(
    caps: Sequence[frozenset[int]],
    r: Sequence[int],
    dead0: frozenset[int],
    K: int,
) -> tuple[int | None, int | None]:
    N = len(caps)
    all_units = frozenset(range(N))
    repairers = [u for u in range(N) if K in caps[u]]
    start = all_units - dead0
    seen = {start}
    queue: deque[tuple[frozenset[int], int]] = deque([(start, 0)])
    t_svc: int | None = None
    t_full: int | None = None
    while queue:
        alive, t = queue.popleft()
        dead = all_units - alive
        if t_svc is None and hall_ok(caps, r, dead):
            t_svc = t
        if not dead:
            t_full = t
            break
        live_repairers = sum(1 for u in repairers if u in alive)
        if live_repairers == 0:
            continue
        k = min(live_repairers, len(dead))
        for chosen in combinations(sorted(dead), k):
            nxt = alive | frozenset(chosen)
            if nxt not in seen:
                seen.add(nxt)
                queue.append((nxt, t + 1))
    return t_svc, t_full


def repair_times(
    caps: Sequence[frozenset[int]],
    r: Sequence[int],
    dead: Iterable[int],
) -> tuple[int | None, int | None]:
    """(t_svc, t_full) starting from damage set `dead`. K is taken as len(r)."""
    return _search(caps, r, frozenset(dead), len(r))
