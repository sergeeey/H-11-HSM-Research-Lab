import numpy as np
import traps_random as R
import traps_asym as A
for name, e in (('slow', A.slow), ('fast', A.fast)):
    P = R.build(4, e, 0.01, True)
    Pn = R.build(4, e, 0.01, False)
    print(name, 'full P:\n', np.round(P, 4))
    print(name, 'nat P:\n', np.round(Pn, 4))
