"""Two separate reserve criteria, long horizon (02.12.2026).

  F_inf(T)  = Fmin(T): guaranteed total reward under the worst open-loop protocol (adversarial
              damage). Its plateau F_inf = lim Fmin(T) is the 'worst-case reserve'.
  A*(T)     = (Fmax(T) - Fmax(T-2)) / 2: the slope of the optimal cumulative reward, i.e. the
              sustainable optimal average.
The ratio Fmin/Fmax -> 0 for every organization (Fmin plateaus, Fmax grows), so it cannot
rank reproducibility; the plateau F_inf is the candidate criterion.

Run:  python plateau_criteria.py
"""

from fractions import Fraction as F

from spread_criterion import maxmin_float


if __name__ == "__main__":
    K = 2
    d0, eta = F(1, 5), F(1, 10)
    cases = [
        ("s=1/2 e0=3/5: concentrate D1", (d0, eta, F(3, 5), F(1, 2), F(0))),
        ("s=1/2 e0=3/5: deep priority", (d0, eta, F(3, 5), F(0), F(1, 2))),
        ("s=5/6 e0=3/10: concentrate D1", (d0, eta, F(3, 10), F(5, 6), F(0))),
        ("s=5/6 e0=3/10: equal split", (d0, eta, F(3, 10), F(5, 12), F(5, 12))),
    ]
    Ts = [6, 8, 10, 12, 14, 16]
    for label, P in cases:
        print(label)
        prev = {}
        for T in Ts:
            fmax, fmin = maxmin_float(K, P, T)
            prev[T] = (fmax, fmin)
            slope = (fmax - prev[T - 2][0]) / 2 if (T - 2) in prev else float("nan")
            print(f"   T={T:2d} Fmin={fmin:8.4f}  Fmax={fmax:8.4f}  A*(slope)={slope:.4f}")
