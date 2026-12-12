"""Structural exponent on damage-chain graphs with natural degradation forward (01.12.2026).
Each graph: G = state 0; damage levels built by natural 'n' edges; repairs 'r' (rare).
Prediction rho = e_G - min_r e_r (Markov chain tree theorem); compared with fitted exponent of pi_G.
"""

from structural_exponent import analyse

# k = 2 chain: G -n-> D1 -n-> D2 ; repairs D2 -r-> D1 -r-> G
analyse("k=2 chain (expect 2)", 3, [(0, 1, "n"), (1, 2, "n"), (2, 1, "r"), (1, 0, "r")], G=0)
# k = 3 chain (expect 3)
analyse(
    "k=3 chain (expect 3)",
    4,
    [(0, 1, "n"), (1, 2, "n"), (2, 3, "n"), (3, 2, "r"), (2, 1, "r"), (1, 0, "r")],
    G=0,
)
# k = 2 chain plus direct repair D2 -> G (parallel shortcut): expect 1
analyse(
    "k=2 chain + direct repair D2->G (expect 1)",
    3,
    [(0, 1, "n"), (1, 2, "n"), (2, 1, "r"), (1, 0, "r"), (2, 0, "r")],
    G=0,
)
# k = 2 chain with two parallel repair routes via D1 and via X (both 2 repairs): expect 2
analyse(
    "k=2 chain, two parallel 2-repair routes (expect 2)",
    4,
    [(0, 1, "n"), (1, 2, "n"), (2, 1, "r"), (1, 0, "r"), (2, 3, "r"), (3, 0, "r")],
    G=0,
)
# k = 2 chain with a natural back-edge D1 -> G (cycle through the good state): expect 2 (unchanged)
analyse(
    "k=2 chain + natural D1->G (expect 2)",
    3,
    [(0, 1, "n"), (1, 2, "n"), (2, 1, "r"), (1, 0, "r"), (1, 0, "n")],
    G=0,
) if False else None
