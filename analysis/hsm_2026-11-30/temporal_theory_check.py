"""Independent symbolic check of the VOI threshold theory (temporal laws, 01.12.2026).

Model (a = 1, p = a*r): nu = 1 - d, mu = nu*(1 - q - p), pi_t = P(state G at t) under 'always diagnose'.
Recursion: pi_{t+1} = mu*pi_t + p, pi_0 = 1.
Delta(t) = pi_t - nu^t (difference in G-probability vs never diagnosing).
F(T) = sum_{t=1}^T Delta(t).

Checks:
 (1) Delta(t+1) = mu*Delta(t) + p - (p+q)*nu^(t+1)            (user's recursion)
 (2) closed form Delta(t) = p*(1-mu^t)/(1-mu) + mu^t - nu^t     (mu != 1)
 (3) F(T) polynomial/rational structure and factorisation for T = 2, 3, 4
 (4) explicit radical-solvability of F(3)=0 (cubic) and F(4)=0 (quartic) after clearing denominators
"""

import sympy as sp

d, q, p = sp.symbols("d q p")
nu = 1 - d
mu = nu * (1 - q - p)

# pi_t recursion
pi = [sp.Integer(1)]
for t in range(0, 6):
    pi.append(sp.expand(mu * pi[-1] + p))
Delta = [sp.expand(pi[t] - nu**t) for t in range(len(pi))]

# (1) recursion check
ok1 = all(
    sp.simplify(Delta[t + 1] - (mu * Delta[t] + p - (p + q) * nu ** (t + 1))) == 0
    for t in range(0, 5)
)
print("(1) user recursion holds for t=0..4:", ok1)

# (2) closed form
ok2 = all(
    sp.simplify(Delta[t] - (p * (1 - mu**t) / (1 - mu) + mu**t - nu**t)) == 0 for t in range(1, 6)
)
print("(2) closed form for Delta(t) holds for t=1..5:", ok2)

# (3) F(T) and factorisation (numerator after combining over (1-mu))
for T in (2, 3, 4):
    F = sum(Delta[1 : T + 1])
    Fr_ = sp.together(sp.simplify(F))
    num, den = sp.fraction(Fr_)
    num_f = sp.factor(num)
    print(f"(3) T={T}: numerator factor over p, q, d:")
    print("    ", num_f)
    print(f"    degree in p of numerator: {sp.degree(sp.expand(num), p)}")

# (4) radical solvability: solve F(T)=0 for p at fixed numeric d, q to inspect structure
dv, qv = sp.Rational(1, 5), sp.Rational(1, 10)
for T in (3, 4):
    F = sum(Delta[1 : T + 1]).subs({d: dv, q: qv})
    num, _ = sp.fraction(sp.together(sp.simplify(F)))
    poly = sp.Poly(sp.expand(num), p)
    print(f"(4) T={T}, d=1/5, q=1/10: numerator degree in p = {poly.degree()}")
    print("    factor list:", sp.factor_list(poly.as_expr()))
    roots = sp.Poly(sp.expand(num), p).nroots()
    print("    numeric roots:", [complex(r) for r in roots])
