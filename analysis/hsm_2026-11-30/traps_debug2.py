from collections import Counter
import traps_random as R
c = Counter()
for trial in range(300):
    e = R.random_graph(4)
    rho = R.rho_of(4, e)
    flo = R.F(4, e, 1e-9, 200); fhi = R.F(4, e, 1.0, 200)
    c[(rho, None if flo is None else flo > 0, None if fhi is None else fhi > 0)] += 1
for k, v in sorted(c.items(), key=lambda kv: str(kv[0])):
    print(k, v)
