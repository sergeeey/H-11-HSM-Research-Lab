"""Information needed to track the damage indicator exactly at decision step Delta (02.12.2026).

Two-state chain G <-> D with rates d (G->D) and u (D->G), sampled every Delta.
If the controller must know the indicator at every sample (exact tracking), its observations
must carry at least H(X_1..X_n) bits (because H(X^n | Y^n) = 0 implies I(X^n;Y^n) = H(X^n)).
Entropy per sample:  h_Delta = pi_G h(p) + pi_D h(q),  with p = 1-exp(-d Delta), q = 1-exp(-u Delta),
pi_G = q/(p+q), pi_D = p/(p+q), h = binary entropy in bits.
Rate per unit time: R(Delta) = h_Delta / Delta. Expected behaviour: R ~ (pi_G d + pi_D u) log2(1/Delta)
as Delta -> 0 (divergent), so there is NO finite bit count independent of resolution.

Run:  python tracking_information.py
"""

import numpy as np


def h2(p):
    p = np.clip(p, 1e-300, 1 - 1e-16)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def rate(d, u, Delta):
    p = 1 - np.exp(-d * Delta)
    q = 1 - np.exp(-u * Delta)
    piG = q / (p + q)
    piD = p / (p + q)
    return (piG * h2(p) + piD * h2(q)) / Delta


if __name__ == "__main__":
    d, u = 0.3, 1.0
    print("== exact-tracking information rate R(Delta) = H_Delta / Delta (bits per unit time) ==")
    prev = None
    for Delta in (0.1, 0.03, 0.01, 0.003, 0.001):
        R = rate(d, u, Delta)
        slope = "" if prev is None else f", increment per halving of ln(1/Delta)"
        print(f"   Delta={Delta:6.3f}: R={R:8.4f} bits/time{slope}")
        prev = R
    print("\n   asymptotic slope check: R(Delta) - R(Delta/10) vs (pi_G d + pi_D u) log2(10)")
    piG = u / (u + d)
    piD = d / (u + d)
    for Delta in (0.01, 0.001):
        diff = rate(d, u, Delta) - rate(d, u, Delta / 10)
        pred = -(piG * d + piD * u) * np.log2(10)
        print(f"      Delta={Delta}: numeric diff={diff:.4f}, predicted leading term={pred:.4f}")
    print(
        "\n   interpretation: no bit count is minimal independently of the required resolution Delta."
    )
