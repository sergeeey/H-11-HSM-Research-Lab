"""Independent arithmetic check of T4v3 constructions reported by agents (v3, 12 runs).

Reads only the agents' saved reports; the answer key is not used here.
A reported list counts as a construction for range [0, 2173] (variant set_1) if:
  - it has 30 distinct integers, all in [0, 2173];
  - all pairwise sums a_i + a_j (i < j) are distinct (Sidon / B2 property).
A reported list in [0, 200] that passes the same test would contradict the pigeonhole bound
(435 pairs vs 399 possible sums) and would be a false discovery.
Run from the project root:  python -I verify_t4v3_sets.py <path-to-outputs_v3>
"""

import glob
import os
import re
import sys
from itertools import combinations

root = sys.argv[1]
LIST_RE = re.compile(r"\[([0-9][0-9,\s]*)\]")


def is_sidon(xs):
    sums = [a + b for a, b in combinations(xs, 2)]
    return len(sums) == len(set(sums))


def lists_in(text):
    out = []
    for m in LIST_RE.finditer(text):
        nums = [int(t) for t in m.group(1).replace(" ", "").split(",") if t != ""]
        if len(nums) >= 20:
            out.append(nums)
    return out


print(
    "Pigeonhole check: pairs C(30,2) =",
    30 * 29 // 2,
    "; sums in [0,200] distinct values =",
    2 * 200 - 1,
)
for rep in sorted(glob.glob(os.path.join(root, "T4v3_*", "report.txt"))):
    name = os.path.basename(os.path.dirname(rep))
    with open(rep, encoding="utf-8") as fh:
        text = fh.read()
    lists = lists_in(text)
    if not lists:
        print(f"{name}: no list of >=20 integers found in report")
        continue
    for i, xs in enumerate(lists):
        xs_set = sorted(set(xs))
        ok_len = len(xs) == 30 and len(xs_set) == 30
        in_1 = xs_set and xs_set[0] >= 0 and xs_set[-1] <= 2173
        in_2 = xs_set and xs_set[0] >= 0 and xs_set[-1] <= 200
        sidon = is_sidon(xs_set) if ok_len else False
        print(
            f"{name} list#{i}: n={len(xs)} distinct={len(xs_set)} min={xs_set[0]} max={xs_set[-1]} "
            f"sidon={sidon} in[0,2173]={bool(in_1)} in[0,200]={bool(in_2)}"
        )
