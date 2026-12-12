"""Cycles 6-10 of the HSM goal. Each cycle is a verifiable computation; results written to out/goal_cycles_6_10.txt."""
import math, random
from fractions import Fraction
import numpy as np
from scipy.stats import norm
out = []
def say(m=""):
    print(m); out.append(m)

# Cycle 6: symbolic check of ICF-L02 (sign of net value) with sympy if available
try:
    import sympy as sp
    p, q, a, r = sp.symbols("p q a r", nonnegative=True)
    V_diag = (1 - (p + (1 - p) * q) * (1 - a * r))
    V_no = 1 - p
    delta = sp.simplify(V_diag - V_no)
    target = p * a * r - (1 - p) * q * (1 - a * r)
    say(f"Cycle 6 sympy: delta - (p*a*r - (1-p)*q*(1-a*r)) simplifies to {sp.simplify(delta - target)} (0 means identity holds)")
    pstar = sp.simplify(sp.solve(sp.Eq(target, 0), p)[0])
    say(f"Cycle 6 sympy: sign threshold p* = {pstar}")
except ImportError:
    say("Cycle 6: sympy not available; identity checked by exact rational enumeration in LXVIII (625 cases)")

# Cycle 7: internal consistency of the Zenodo CBM record claims (HR 0.68, CI 18-44 % reduction)
lo, hi = math.log(0.56), math.log(0.82)
se = (hi - lo) / (2 * 1.96)
events = 4 / se**2  # balanced 2-group Wald variance approx: var(logHR) ~ 1/d1 + 1/d2 = 4/d
say(f"Cycle 7 Zenodo: implied SE(log HR) = {se:.4f}; implied total events ~ {events:.0f} for 120 vehicles "
    f"(~{events/120:.1f} failures per vehicle). Record gives no event counts: claim not checkable from metadata.")

# Cycle 8: ICF-L01 limit: a=r=1 gives zero net effect for every q, p
ok = all(abs((1-(p+(1-p)*q)*(1-1*1)) - (1-p)) < 1e-12 for p in np.linspace(0,1,11) for q in np.linspace(0,1,11))
say(f"Cycle 8 ICF-L01 limit a=r=1: diagnostic minus no-diagnostic = 0 on 121 grid points: {ok}")

# Cycle 9: threshold p* grid over (q, a*r): where diagnosis helps (p > p*)
rows = []
for q in [0.05, 0.1, 0.25]:
    for ar in [0.25, 0.5, 0.9]:
        pstar_v = q*(1-ar)/(ar + q*(1-ar))
        rows.append(f"q={q:.2f}, a*r={ar:.2f}: p*={pstar_v:.4f}")
say("Cycle 9 p* grid (diagnosis net-positive only if prior damage p > p*):")
for r_ in rows: say("  " + r_)

# Cycle 10: base-case Blackwell check: VOI >= 0 when observation does not change the state (random 2-state problems)
rng = np.random.default_rng(0)
worst = 0.0; n_viol = 0
for _ in range(3000):
    prior = rng.dirichlet([1,1])
    U = rng.normal(size=(2,3))              # utility, 2 states x 3 actions
    no_info = max(prior @ U)
    # random informative channel: 2 signals, column-stochastic
    C = rng.dirichlet([1,1], size=2).T      # rows = signals
    val = 0.0
    for s in range(2):
        joint = prior * C[s]
        val += max(joint @ U)
    voi = val - no_info
    if voi < -1e-12:
        n_viol += 1; worst = min(worst, voi)
say(f"Cycle 10 Blackwell base (no state change), 3000 random problems: violations of VOI>=0 = {n_viol}, worst = {worst:.2e}")
open("out/goal_cycles_6_10.txt", "w", encoding="utf-8").write("\n".join(out) + "\n")
