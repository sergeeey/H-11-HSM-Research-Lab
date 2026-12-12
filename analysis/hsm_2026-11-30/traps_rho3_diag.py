from collections import Counter
import traps_rho3 as B
import traps_random as R
import numpy as np
c = Counter()
B.rng = np.random.default_rng(9)
R.P_MAX = 0.5
for _ in range(20000):
    n = int(B.rng.choice([5, 6, 7, 8]))
    e = B.gen(n)
    ev = B.tree_info(n, e)
    if ev is None: c['no_tree'] += 1; continue
    rho = ev[0] - min(ev.values())
    if rho not in (3, 4): continue
    lo = R.F(n, e, 1e-9, 200); hi = R.F(n, e, 0.5, 200)
    if lo is None or hi is None: c['build_none'] += 1; continue
    c[('lo<0' if lo < 0 else 'lo>0', 'hi>0' if hi > 0 else 'hi<0')] += 1
print(c)
