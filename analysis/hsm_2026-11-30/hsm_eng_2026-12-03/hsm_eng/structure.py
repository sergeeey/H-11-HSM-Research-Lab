"""Structural kernel: unrecoverable sets and trap detection on AND-OR input graphs.

Independent of dynamics, policies and simulation. Input is only the effective input sets:
  Rs[i] -- repair inputs of component i (R_eff), Ds[i] -- detection inputs of component i (D_eff).
A component i in damaged set X is repairable (eventually, with unlimited slots and no time) when
some repair input AND some detection input is functional, i.e. outside the damaged set.

Definitions
-----------
Trap T (inside X): every i in T has Rs[i] subset of T or Ds[i] subset of T. Nothing in T can be
  repaired while T stays damaged, because each i in T lacks a functional R- or D-input.
Largest trap T*(X): union of all traps inside X. Computed as the greatest fixed point by
  deleting from X every i violating the condition, until nothing changes.

Closure theorem (structural, no time): the set of components that can ever be repaired from damage
X equals X minus T*(X).
Proof. Let R be the damaged residue when no further repair is eligible (repairs run until stuck).
  (a) R is a trap inside X: every i in R is not eligible at the end, so Rs[i] or Ds[i] has no
      functional element, i.e. lies inside R. Hence R is contained in T*(X).
  (b) T*(X) is never repaired: take the first repair of an element i of T*(X). At that moment all
      of T*(X) is still damaged, so Rs[i] or Ds[i] (which lies inside T*(X)) has no functional
      element, so i is not eligible. Contradiction. Hence T*(X) is contained in R.
Together R = T*(X), so the repairable set is X minus T*(X). Verified exhaustively on the reference
topology (2^17 subsets) in stage 3; see tests/test_structure.py for the randomised check.
Literature status: the fixed-point view matches standard AND-OR graph reachability; the exact
citation is not verified here ([MEMORY]).

Public API: largest_trap_sets, unrecoverable_residue, has_trap, repairable_set.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence


def largest_trap_sets(
    Rs: Sequence[frozenset[int]], Ds: Sequence[frozenset[int]], X: Iterable[int]
) -> frozenset[int]:
    """Largest trap T*(X) inside the damaged set X (greatest fixed point)."""
    T = set(X)
    changed = True
    while changed:
        changed = False
        for i in list(T):
            if not (Rs[i] <= T or Ds[i] <= T):
                T.discard(i)
                changed = True
    return frozenset(T)


def unrecoverable_residue(
    Rs: Sequence[frozenset[int]], Ds: Sequence[frozenset[int]], X: Iterable[int]
) -> frozenset[int]:
    """Alias with the meaning used in the closure theorem: components never repairable from X."""
    return largest_trap_sets(Rs, Ds, X)


def repairable_set(
    Rs: Sequence[frozenset[int]], Ds: Sequence[frozenset[int]], X: Iterable[int]
) -> frozenset[int]:
    """Components of X that can be repaired eventually (closure theorem: X minus T*(X))."""
    X = frozenset(X)
    return X - largest_trap_sets(Rs, Ds, X)


def has_trap(Rs: Sequence[frozenset[int]], Ds: Sequence[frozenset[int]], X: Iterable[int]) -> bool:
    """True when at least one component of X is unrecoverable from X."""
    return bool(largest_trap_sets(Rs, Ds, X))


def brute_repairable(
    Rs: Sequence[frozenset[int]], Ds: Sequence[frozenset[int]], X: Iterable[int]
) -> frozenset[int]:
    """Reference implementation: repeat repairs until none is eligible (independent of the trap code).
    Used by tests to check the closure theorem; repairs only add functional inputs, so the order of
    repairs does not change the final residue."""
    D = set(X)
    n = len(Rs)
    while True:
        F = frozenset(range(n)) - frozenset(D)
        ready = [i for i in D if (Rs[i] & F) and (Ds[i] & F)]
        if not ready:
            return frozenset(D)
        D.discard(ready[0])
