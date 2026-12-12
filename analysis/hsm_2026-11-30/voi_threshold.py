"""Closed form of F(T) = V_always(T) - V_nodiag(T) and its sign threshold in p = a*r (a = 1).

Chains (state G/B, reward 1 at each step end in G, start G):
  never (u = 0):  G -> B w.p. d;  B stays B.
  always (u = 1): from G: to G w.p. alpha = (1-d)(1-q) + d*p, to B w.p. 1 - alpha.
                  from B: to G w.p. p, stays B w.p. 1 - p.
F(T) = sum_{t=1}^T P_always(G at t) - sum_{t=1}^T (1-d)^t.
"""

import sympy as sp

d, q, p = sp.symbols("d q p")
alpha = (1 - d) * (1 - q) + d * p
M = sp.Matrix([[alpha, p], [1 - alpha, 1 - p]])  # column j = from state j; rows: to G, to B
# P(state) column vector, start G = (1, 0)
pi = sp.Matrix([1, 0])
never_sum = 0
always_sum = 0
results = {}
for T in range(1, 4):
    pi = M * pi
    always_sum += pi[0]
    never_sum += (1 - d) ** T
    F = sp.factor(sp.simplify(always_sum - never_sum))
    results[T] = F
    print(f"T={T}: F(T) = {F}")
    # threshold in p (for given d,q): solve F=0
    sol = []
    pass
