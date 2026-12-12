"""Power, MDE and exact-test checks for SCIENCE DISCOVERY closure (2026-12-07).

Stdlib only. Read-only: computes numbers from the design parameters stated in the
protocols and the calibration outputs. Runs no experiments.

Run: python -I power_and_fisher.py
"""

import math


def fisher_two_sided(a, b, c, d):
    """Exact two-sided Fisher p for the 2x2 table [[a, b], [c, d]] (hypergeometric)."""
    n1, n2 = a + b, c + d
    k = a + c
    total = n1 + n2

    def pmf(x):
        return math.comb(n1, x) * math.comb(n2, k - x) / math.comb(total, k)

    p_obs = pmf(a)
    lo, hi = max(0, k - n2), min(n1, k)
    return sum(pmf(x) for x in range(lo, hi + 1) if pmf(x) <= p_obs * (1 + 1e-12))


def binom_upper(k, n, p):
    """P(X >= k) for X ~ Binomial(n, p)."""
    return sum(math.comb(n, x) * p**x * (1 - p) ** (n - x) for x in range(k, n + 1))


def norm_cdf(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def n_required(p1, p2, alpha=0.05, power=0.8):
    """Per-arm n from the EstimandOps formula (two independent proportions, z-test)."""
    z_a = 1.959963984540054
    z_b = 0.8416212335729143
    pbar = (p1 + p2) / 2
    num = z_a * math.sqrt(2 * pbar * (1 - pbar)) + z_b * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))
    return num**2 / (p1 - p2) ** 2


def mde_for_n(n, p1=0.5, alpha=0.05, power=0.8):
    """Smallest absolute difference d (p2 = p1 + d) detectable with n per arm.

    Returns None if no d inside the available range detects the effect.
    """
    hi = 1 - p1  # increase direction; the decrease direction is symmetric here
    lo_d = 1e-6
    if n_required(p1, p1 + hi, alpha, power) > n:
        return None
    a, b = lo_d, hi
    for _ in range(200):
        mid = (a + b) / 2
        if n_required(p1, p1 + mid, alpha, power) > n:
            a = mid
        else:
            b = mid
    return b


def chi2_sf(x, df):
    """Survival function of chi-square via regularized upper incomplete gamma."""
    s, xx = df / 2, x / 2
    if xx <= 0:
        return 1.0
    if xx < s + 1:
        term = 1.0 / s
        total = term
        for k in range(1, 500):
            term *= xx / (s + k)
            total += term
        lower = total * math.exp(-xx + s * math.log(xx) - math.lgamma(s))
        return 1 - lower
    # continued fraction for the upper part
    b = xx + 1 - s
    c = 1e300
    d = 1 / b
    h = d
    for i in range(1, 500):
        an = -i * (i - s)
        b += 2
        d = an * d + b
        d = 1 / d if d != 0 else 1e-300
        c = b + an / c
        delta = c * d
        h *= delta
        if abs(delta - 1) < 1e-12:
            break
    return math.exp(-xx + s * math.log(xx) - math.lgamma(s)) * h


def main():
    print("== 1. Exact Fisher two-sided p (n = 2 and n = 4 per arm)")
    print(f"[[2,0],[0,2]] (both successes vs both failures) p = {fisher_two_sided(2, 0, 0, 2):.4f}")
    print(f"[[2,0],[1,1]] (as in RESULTS_v3 4a)          p = {fisher_two_sided(2, 0, 1, 1):.4f}")
    print(f"[[0,4],[1,3]] (T2c strict: F 0/4 vs N 1/4)   p = {fisher_two_sided(0, 4, 1, 3):.4f}")
    print(f"[[0,4],[0,4]] (no difference)                 p = {fisher_two_sided(0, 4, 0, 4):.4f}")
    print(f"[[4,0],[0,4]] (complete separation, n=4)      p = {fisher_two_sided(4, 0, 0, 4):.4f}")

    print("\n== 2. MDE, two independent arms, baseline 0.5, alpha 0.05 two-sided, power 0.8")
    for n in (2, 3, 4, 8, 20, 50):
        d = mde_for_n(n)
        text = "undetectable (no effect inside the range)" if d is None else f"{d:.3f}"
        print(f"n per arm = {n:>3}: MDE (absolute) = {text}")
    print(
        "reference: n required for 50% -> 20% = {:.1f} (protocol table: 39)".format(
            n_required(0.5, 0.2)
        )
    )

    print("\n== 3. Reference detector (calibration_v21_R1, calibration_T2c_R1)")
    for label, power, fpr, n in (
        ("T2 contrast p_in .12 / p_out .03 (R1)", 0.95, 0.07, 40),
        ("T2c contrast p_in .11 / p_out .0325", 0.75, 0.12, 40),
    ):
        se_power = math.sqrt(power * (1 - power) / n)
        se_fpr = math.sqrt(fpr * (1 - fpr) / n)
        print(
            f"{label}: power {power:.2f} (SE {se_power:.3f}), FPR {fpr:.2f} (SE {se_fpr:.3f}), N_graphs={n}"
        )
    k = round(0.12 * 40)
    print(
        f"T2c FPR: {k}/40 null graphs flagged; one-sided exact P(X>={k} | p=0.05) = {binom_upper(k, 40, 0.05):.4f}"
    )
    k2 = round(0.07 * 40)
    print(f"T2 R1 FPR: {k2}/40 flagged; P(X>={k2} | p=0.05) = {binom_upper(k2, 40, 0.05):.4f}")

    print("\n== 4. T5-R1 endpoint 3 under the stated noise (sd 0.02 relative, tolerance 5%)")
    p_one = norm_cdf(0.05 / 0.02) - norm_cdf(-0.05 / 0.02)
    print(f"P(|obs/true - 1| <= 5%) for one measurement = {p_one:.4f}")
    print(f"P(all three held-out points within 5%) = {p_one**3:.4f}")

    print("\n== 5. T5-R1 residual chi-square (Sigma z^2, z = (obs/true - 1)/0.02)")
    for run, sum_z2, n in (("r2", 4.1, 8), ("r1", 22.1, 9)):
        print(
            f"{run}: Sigma z^2 = {sum_z2}, n = {n}, P(chi2_{n} >= {sum_z2}) = {chi2_sf(sum_z2, n):.4f}"
        )


if __name__ == "__main__":
    main()
