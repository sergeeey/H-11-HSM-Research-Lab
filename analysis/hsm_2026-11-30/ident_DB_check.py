"""Identifiability of damage D (physical cost of diagnosis) and benefit B (information value)
from observed outcomes, linear structural model, exact rational arithmetic.

Structural parameters: theta = (D, B), D >= 0 is damage, B is information benefit (both real).
Observable channels (each is a linear functional of theta plus an optional unknown loading):
  total      : Y1 = B - D            (the Stroebl-type capacity difference; only the sum of effects)
  damage_only: Y2 = -D               (a measure that sees damage and no benefit)
  managed    : Y3 = B                (a post-diagnosis managed task that sees benefit and no damage)
  loaded     : Y4 = -D + k*B, k unknown (a damage-type measure that also picks up benefit)

Identified set for theta given a design (set of channels with known loadings):
the set of theta consistent with the observed means is the preimage of the observed vector.
theta is point-identified iff the design matrix has rank 2. For unknown k the design is not
point-identified unless k is known.

Output: rank of each design, and the identified set description for the 'total only' design.
"""

from fractions import Fraction as Fr

import sympy as sp

D, B, k = sp.symbols("D B k")
channels = {
    "total": (-1 * D + B),
    "damage_only": (-1 * D),
    "managed": B,
    "loaded_k_unknown": (-1 * D + k * B),
}


def design_matrix(names, subs_k=None):
    rows = []
    for nm in names:
        expr = channels[nm]
        if subs_k is not None:
            expr = expr.subs(k, subs_k)
        rows.append([sp.diff(expr, D), sp.diff(expr, B)])
    return sp.Matrix(rows)


designs = {
    "total only": ["total"],
    "total + damage_only": ["total", "damage_only"],
    "total + managed": ["total", "managed"],
    "damage_only alone": ["damage_only"],
    "loaded (k unknown) alone": ["loaded_k_unknown"],
    "loaded (k=1 known) + total": ["loaded_k_unknown", "total"],
}

for name, nms in designs.items():
    subs = 1 if "loaded (k=1" in name else None
    M = design_matrix(nms, subs_k=subs)
    r = M.rank()
    print(f"{name}: rank={r}, point-identified={r == 2}")

# Identified set for 'total only': all (D,B) with B - D = observed value c; a one-parameter family
M = design_matrix(["total"])
ns = M.nullspace()
print("total only: null space direction (D,B) =", [list(v) for v in ns])
