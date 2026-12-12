"""Check the universal upper bounds and generic equality (02.12.2026).

Universal (proved in RESULTS_structural_memory_2026-12-02b.md, for all parameters):
  full repair:    dim V <= 3K+1          (N contains W_full = span{e_D1,K-1 - e_D1,K, e_D2,K-1 - e_D2,K})
  partial repair: dim V <= 3K  (K>=2)    (N contains W_full plus e_D2,K-2 - e_D2,K-1)
                  dim V <= 4   (K=1)
Generic equality is checked here only numerically (exact rationals) for K<=7.

Run:  python bound_check.py
"""

import random
from fractions import Fraction as F

from hankel_exact import observable_dim


def main():
    rng = random.Random(7)
    Ks = range(1, 8)
    violations = []
    rows = []
    for trial in range(12):
        P = (
            F(rng.randint(1, 9), rng.randint(10, 20)),
            F(rng.randint(1, 9), rng.randint(10, 20)),
            F(rng.randint(1, 9), rng.randint(10, 20)),
            F(rng.randint(1, 9), rng.randint(10, 20)),
            F(rng.randint(1, 9), rng.randint(10, 20)),
        )
        full = []
        part = []
        for K in Ks:
            df = observable_dim(K, True, P)[0]
            dp = observable_dim(K, False, P)[0]
            full.append(df)
            part.append(dp)
            if df > 3 * K + 1:
                violations.append(("full", K, df, P))
            cap_p = 4 if K == 1 else 3 * K
            if dp > cap_p:
                violations.append(("partial", K, dp, P))
        rows.append((full, part))
    print("violations of universal bounds:", len(violations))
    for v in violations[:5]:
        print("  ", v)
    print("generic-looking rows (full, partial) for K=1..7:")
    for full, part in rows:
        print(f"  full={full}  partial={part}")


if __name__ == "__main__":
    main()
