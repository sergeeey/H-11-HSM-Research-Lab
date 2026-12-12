"""Scalar closure test for the functional reserve (02.12.2026).
R[lam] = (alpha/(1-s)) * int_0^inf exp(-B(u)) du, B(u) = beta0 * int_0^u lam(v) dv   (alpha/(1-s) = 0.5, beta0 = 1).
Stationary law: pi_G(p) is INVARIANT under joint scaling (beta,gamma) -> lam*(beta,gamma) at every p (exact), so the
current stationary functionality does not depend on lam at all.
Schedules with equal reserve R = 0.25 (= constant lam = 2):
  A: lam = 1 on [0,a), then lam = 3 (a = ln(4/3));  R_A = 0.25
  C: lam = 2 constant;                                  R_C = 0.25
Response to the same further multiplicative wear (lam -> 2*lam):
  A -> lam = 2 on [0,a), 6 after;  C -> lam = 4 constant.
Scalar closure R_next = f(c) R would require equal responses. Test.
"""

import math

a = math.log(4 / 3)


def R_piecewise(l1, l2, a_):
    """lam = l1 on [0,a_), l2 after. R = 0.5 * int exp(-B)."""
    e = math.exp(-l1 * a_)
    integral = (1 - e) / l1 + e / l2
    return 0.5 * integral


def R_const(l):
    return 0.5 / l


RA = R_piecewise(1.0, 3.0, a)
RC = R_const(2.0)
print(f"R_A={RA:.6f}, R_C={RC:.6f} (equal current reserve)")
RA2 = R_piecewise(2.0, 6.0, a)
RC2 = R_const(4.0)
print(f"after the same multiplicative wear (x2): R_A2={RA2:.6f}, R_C2={RC2:.6f}")
print(
    f"ratio R_next/R: A -> {RA2 / RA:.6f}; C -> {RC2 / RC:.6f}  (scalar closure would need equal ratios)"
)
