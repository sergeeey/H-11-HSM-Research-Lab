import numpy as np
import traps_random as R
from collections import Counter
c = Counter()
for trial in range(300):
    edges = R.random_graph(4)
    if not edges:
        c['empty'] += 1; continue
    rho = R.rho_of(4, edges)
    if rho is None:
        c['rho_none'] += 1; continue
    flo = R.F(4, edges, 1e-9, 200)
    fhi = R.F(4, edges, 1.0, 200)
    if flo is None or fhi is None:
        c['build_none'] += 1; continue
    c[('rho', rho, 'sign_lo', flo > 0, 'sign_hi', fhi > 0)] += 1
for k, v in sorted(c.items(), key=lambda kv: str(kv[0])):
    print(k, v)
