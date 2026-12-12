"""Unobservable bases for K=3,4 at generic parameters (alt1), both repair types (02.12.2026).

Run:  python unobs_scan.py
"""

from hankel_exact import PARAMS
from unobservable_basis import show

if __name__ == "__main__":
    alt = PARAMS["alt1"]
    for K in (3, 4):
        show(K, True, alt, "generic alt1")
        show(K, False, alt, "generic alt1")
