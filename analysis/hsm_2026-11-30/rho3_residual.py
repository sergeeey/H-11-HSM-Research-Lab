import math
import rho3_critical as C
al = C.alpha_star
for T in (10**3, 3*10**3, 10**4):
    for y in (2.0, 4.0, 6.0):
        p = y / T
        res = C.F(T, p, al) - T * C.pi_G(p, al) + C.R * math.exp(-C.nu * p * T)
        print(f'T={T}, y={y}: Res={res:.6e}, Res/p={res / p:.6f}')
