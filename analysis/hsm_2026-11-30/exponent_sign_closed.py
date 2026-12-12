"""Closed form of S_N - R'_0 and of the exponent constant x*_k (01.12.2026).

Derivation: as p -> 0, pi_G(p) -> 0, so R'_0 = sum_{t>=1} P_0(G_t | G_0), where P_0 is the chain with p = 0.
At p = 0 the only way to be in G at time t is to stay in G each step: r := (1-d)(1-q),
so R'_0 = r/(1-r) = (1-d)(1-q)/(d+q-dq).   S_N = (1-d)/d.
S_N - R'_0 = q(1-d) / (d (d+q-dq)) > 0  for all 0<d<1, 0<q<1.
x*_k = (S_N - R'_0)/K_k = q * d^{k-2} * (1-d)^{2-k}.
Checks: R'_0 numerically vs transient_sum at small p; x*_k vs the numeric constants in RESULTS_exponent_theorem.
"""

from exponent_lemmas import build, transient_sum

grid = [(0.01, 0.01), (0.1, 0.2), (0.3, 0.5), (0.6, 0.1), (0.9, 0.01)]
print("R0 closed form vs numeric (k=2, small p):")
for d, q in grid:
    r = (1 - d) * (1 - q)
    closed = r / (1 - r)
    num = transient_sum(build(2, 1e-5, d, q), T=20000)
    print(f"   d={d} q={q}: closed={closed:.6f} numeric={num:.6f}")

print("sign and x*_k closed form:")
for d, q in grid:
    SN = (1 - d) / d
    R0 = (1 - d) * (1 - q) / (d + q - d * q)
    gap = SN - R0
    formula_gap = q * (1 - d) / (d * (d + q - d * q))
    print(f"   d={d} q={q}: S_N-R0={gap:.6f} (formula {formula_gap:.6f}, positive: {gap > 0})")
    for k in (1, 2, 3, 4):
        xstar = q * d ** (k - 2) * (1 - d) ** (2 - k)
        Kk = ((1 - d) / d) ** (k - 1) / (q + d - q * d)
        print(f"      k={k}: x*={xstar:.6f} = (S_N-R0)/K_k = {gap / Kk:.6f}")
