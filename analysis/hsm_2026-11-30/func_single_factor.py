"""Single-factor control (02.12.2026): two_trap with and without the diagnosis-damage edges from G.
Both have rho=1 and gamma=1; only the 'd' edges from G change. Threshold exponent compared."""
import numpy as np
import traps_random as R
base = [(0,1,'n'),(0,2,'n'),(1,0,'r'),(2,0,'r'),(1,2,'r'),(2,1,'r')]
with_d = base + [(0,1,'d'),(0,2,'d')]
for name, e in (('with d from G', with_d), ('without d from G', base)):
    Ts = [400, 1600, 6400]
    ps = [R.threshold(3, e, T) for T in Ts]
    F0 = R.F(3, e, 0.0, 400)
    print(name, 'F(400,0)=', round(F0, 6), 'p*=', [None if p is None else float(f'{p:.4g}') for p in ps])
    if all(p is not None for p in ps):
        print('   exponent', round(-np.polyfit(np.log(Ts), np.log(ps), 1)[0], 3))
