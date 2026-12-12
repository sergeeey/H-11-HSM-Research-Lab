"""Which parameters make the full-repair observable dimension drop below the generic 3K+1? (02.12.2026)

Scans (exact rationals):
  A) eta fixed = 1/10, d0 varies;
  B) d0 fixed = 1/5, eta varies;
  C) d0 = c*eta for several c, eta varies;
  D) r1, r2 vary at the degenerate point d0=2*eta.
Reports full and partial observable dimensions for K=1..4.

Run:  python degeneracy_ratio_scan.py
"""

from fractions import Fraction as F

from hankel_exact import observable_dim


def dims(P, Ks=(1, 2, 3, 4)):
    full = [observable_dim(K, True, P)[0] for K in Ks]
    part = [observable_dim(K, False, P)[0] for K in Ks]
    return full, part


def show(label, P):
    full, part = dims(P)
    print(f"{label:<42} full={full} partial={part}")


if __name__ == "__main__":
    e0, r1, r2 = F(3, 10), F(4, 5), F(4, 5)

    print("== A) eta = 1/10, vary d0 ==")
    eta = F(1, 10)
    for d0 in [F(1, 10), F(1, 5), F(3, 10), F(1, 3), F(2, 5), F(1, 7)]:
        show(f"d0={d0} eta={eta} (d0/eta={d0 / eta})", (d0, eta, e0, r1, r2))

    print("\n== B) d0 = 1/5, vary eta ==")
    d0 = F(1, 5)
    for eta in [F(1, 20), F(1, 10), F(1, 5), F(1, 4)]:
        show(f"d0={d0} eta={eta} (d0/eta={d0 / eta})", (d0, eta, e0, r1, r2))

    print("\n== C) d0 = c*eta, eta varies ==")
    for c in [F(1), F(2), F(3), F(1, 2)]:
        for eta in [F(1, 7), F(1, 10)]:
            show(f"c={c} eta={eta} d0={c * eta}", (c * eta, eta, e0, r1, r2))

    print("\n== D) degenerate point d0=2eta=1/5, eta=1/10: vary r1, r2 ==")
    d0, eta = F(1, 5), F(1, 10)
    for rr1, rr2 in [(F(1), F(1)), (F(1, 2), F(1, 3)), (F(9, 10), F(0)), (F(0), F(1, 2))]:
        show(f"r1={rr1} r2={rr2}", (d0, eta, e0, rr1, rr2))
