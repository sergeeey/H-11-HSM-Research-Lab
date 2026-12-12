import numpy as np
import traps_random as R
import traps_asym as A
p = 0.05
for name, e in (('slow', A.slow), ('fast', A.fast)):
    P = R.build(4, e, p, True)
    v = np.array([1.0, 0, 0, 0])
    seq = []
    for t in range(6):
        v = v @ P
        seq.append(round(v[0], 8))
    print(name, seq)
