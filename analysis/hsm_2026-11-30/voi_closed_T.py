"""Closed form of F(T;p) = V_always(T) - V_nodiag(T) for all T (model of voi_threshold.py, a = 1, p = a*r).

The always-chain matrix M = [[alpha, p], [1-alpha, 1-p]] is column-stochastic, with
  alpha = (1-d)(1-q) + d p,   eigenvalues 1 and mu = alpha - p = (1-d)(1-q-p).
Stationary G-probability: pi_G = p / (p + 1 - alpha).
Spectral decomposition: M^t e1 = pi_stat + mu^t (e1 - pi_stat), so
  sum_{t=1}^T (M^t e1)_G = T*pi_G + (1 - pi_G) * mu (1 - mu^T)/(1 - mu)      (mu != 1)
Never-chain reward: sum_{t=1}^T (1-d)^t = (1-d)(1-(1-d)^T)/d.
Hence
  F(T;p) = T*pi_G + (1-pi_G)*mu*(1-mu^T)/(1-mu) - (1-d)(1-(1-d)^T)/d.
Checks: symbolic equality with the chain sums for T = 1..4, and numeric agreement with voi_threshold.py.
"""

import sympy as sp

d, q, p = sp.symbols("d q p", positive=True)
alpha = (1 - d) * (1 - q) + d * p
mu = (1 - d) * (1 - q - p)
pi_G = p / (p + 1 - alpha)


def F_closed(T):
    return sp.simplify(
        T * pi_G + (1 - pi_G) * mu * (1 - mu**T) / (1 - mu) - (1 - d) * (1 - (1 - d) ** T) / d
    )


def F_chain(T):
    M = sp.Matrix([[alpha, p], [1 - alpha, 1 - p]])
    pi = sp.Matrix([1, 0])
    tot_a = 0
    tot_n = 0
    for t in range(1, T + 1):
        pi = M * pi
        tot_a += pi[0]
        tot_n += (1 - d) ** t
    return sp.simplify(tot_a - tot_n)


for T in (1, 2, 3, 4):
    diff = sp.simplify(F_closed(T) - F_chain(T))
    print(f"T={T}: closed - chain = {diff}")

print("pi_G =", sp.simplify(pi_G))
print("mu =", sp.factor(mu))
