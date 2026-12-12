from structural_memory_hankel import hankel_rank
for L in (3, 4, 5):
    for K in (1, 2):
        rf, _ = hankel_rank(K, True, L=L)
        rp, _ = hankel_rank(K, False, L=L)
        print(f'L={L}, K={K}: full={rf}, partial={rp}')
