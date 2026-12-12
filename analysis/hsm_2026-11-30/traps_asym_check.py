import traps_random as R
import traps_asym as A
for p in (0.001, 0.01, 0.1):
    print(p, round(R.F(4, A.slow, p, 200), 6), round(R.F(4, A.fast, p, 200), 6))
