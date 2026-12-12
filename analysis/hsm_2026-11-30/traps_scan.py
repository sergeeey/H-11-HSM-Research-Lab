import traps_random as R
slow = [(0,1,'n'),(0,2,'n'),(0,1,'d'),(0,2,'d'),(1,0,'r'),(2,0,'r'),(1,2,'r'),(2,1,'r')]
for T in (200, 800):
    row = []
    for p in (1e-3, 0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5):
        f = R.F(3, slow, p, T)
        row.append((p, None if f is None else round(f, 3)))
    print('T', T, row)
