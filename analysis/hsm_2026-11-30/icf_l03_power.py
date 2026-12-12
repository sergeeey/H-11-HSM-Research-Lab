"""ICF-L03 sample size per arm for binary success, two-sided alpha, power (CORRECTED, E21).

Standard two-proportion formula (Fleiss/Kelsey, normal approximation):
  n = ( z_{1-a/2} * sqrt(2*pbar*(1-pbar)) + z_{power} * sqrt(p1*(1-p1) + p2*(1-p2)) )^2 / (p1-p2)^2
History: the first version added the two z-terms and then multiplied them again (double counting z);
it overstated n. This version uses each z once. Scenario values only, not data.
"""
import math
from scipy.stats import norm

def n_per_arm(p1, p2, alpha=0.05, power=0.8):
    za, zb = norm.ppf(1 - alpha / 2), norm.ppf(power)
    pbar = (p1 + p2) / 2
    num = (za * math.sqrt(2 * pbar * (1 - pbar)) + zb * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
    return math.ceil(num / (p1 - p2) ** 2)

if __name__ == "__main__":
    cases = [(0.5, 0.4), (0.5, 0.3), (0.8, 0.7), (0.8, 0.6)]
    lines = []
    for p1, p2 in cases:
        lines.append(f"p1={p1:.2f} p2={p2:.2f} (|diff|={abs(p1-p2):.2f}): n per arm = {n_per_arm(p1, p2)}")
    out = "\n".join(lines)
    print(out)
    open("out/icf_l03_power_corrected.txt", "w", encoding="utf-8").write(out + "\n")
