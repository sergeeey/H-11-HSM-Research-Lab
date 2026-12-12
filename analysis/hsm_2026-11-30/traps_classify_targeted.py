"""Classify violating vs stationary rho1=2 graphs from the targeted generator (01.12.2026).

Input: traps_targeted_rows_101.json (795 analysed graphs). Label: violation if local exponent > 0.75.
Shows violation rate by each recorded feature and a shallow decision tree with 5-fold CV accuracy.
"""

import json
from collections import defaultdict

import numpy as np
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier, export_text

rows = json.load(open("traps_targeted_rows_101.json", encoding="utf-8"))
rows = [r for r in rows if abs(r["loc"] - 0.5) < 0.1 or r["loc"] > 0.75]  # drop the 'other' 13
print("graphs used:", len(rows))
y = np.array([1 if r["loc"] > 0.75 else 0 for r in rows])
print("violation base rate:", round(y.mean(), 3))

for key in rows[0]["feats"]:
    buckets = defaultdict(lambda: [0, 0])
    for r, lab in zip(rows, y):
        v = r["feats"][key]
        buckets[v][0] += 1
        buckets[v][1] += lab
    print(
        f"{key}: "
        + "; ".join(
            f"{k}: {b[1]}/{b[0]} violate"
            for k, b in sorted(buckets.items(), key=lambda kv: str(kv[0]))
        )
    )

names = list(rows[0]["feats"].keys())
X = np.array([[float(r["feats"][k]) for k in names] for r in rows])
for depth in (2, 3, 4):
    clf = DecisionTreeClassifier(max_depth=depth, random_state=0)
    acc = cross_val_score(clf, X, y, cv=5).mean()
    print(
        f"decision tree depth {depth}: 5-fold CV accuracy = {acc:.3f} (base {max(y.mean(), 1 - y.mean()):.3f})"
    )
clf = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X, y)
print(export_text(clf, feature_names=names))
