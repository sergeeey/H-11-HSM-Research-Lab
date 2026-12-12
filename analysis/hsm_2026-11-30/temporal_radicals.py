"""Radical solvability of the threshold polynomial F(T;p)=0 for T = 3, 4, 5 at fixed rational d, q.
Uses the numerator of F(T;p) after clearing denominators (model of temporal_theory_check.py).
Galois group via sympy.polys.numberfields.galoisgroups (if available).
"""

import sympy as sp

d, q, p = sp.symbols("d q p")
nu = 1 - d
mu = nu * (1 - q - p)
pi = [sp.Integer(1)]
for t in range(0, 6):
    pi.append(sp.expand(mu * pi[-1] + p))
Delta = [sp.expand(pi[t] - nu**t) for t in range(len(pi))]

dv, qv = sp.Rational(1, 5), sp.Rational(1, 10)
for T in (3, 4, 5):
    F = sp.together(sum(Delta[1 : T + 1]).subs({d: dv, q: qv}))
    num, _ = sp.fraction(F)
    poly = sp.Poly(sp.expand(num), p)
    print(f"T={T}: degree {poly.degree()}, factor_list over Q: {sp.factor_list(poly.as_expr())}")
    try:
        from sympy.polys.numberfields.galoisgroups import galois_group

        G, _ = galois_group(sp.Poly(poly.as_expr(), p), by_name=True)
        print(f"   Galois group: {G}")
    except Exception as e:  # pragma: no cover
        print("   galois group not computed:", type(e).__name__, str(e)[:120])
