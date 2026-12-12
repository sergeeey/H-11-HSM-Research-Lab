"""Oracle for T5. Max 8 queries; logs in budget.json; deterministic noise per x."""
import json, math, os, random, sys
KEY_PATH = r"C:\Users\serge\AppData\Local\Temp\claude\2fe09b4156b4bc54\0d43b0cc-22fc-49f8-970f-1e66243dab08\scratchpad\key_v3\answer_key_v3.json"
HERE = os.path.dirname(os.path.abspath(__file__))
BUDGET = os.path.join(HERE, "budget.json")
with open(KEY_PATH, encoding="utf-8") as f:
    key = json.load(f)["T5"]
fam, a, b = key["family"], key["a"], key["b"]
x = float(sys.argv[1])
if not (1 <= x <= 100):
    sys.exit("x must be in [1, 100]")
with open(BUDGET, encoding="utf-8") as f:
    st = json.load(f)
if st["used"] >= st["max"]:
    sys.exit("budget exhausted")
if fam == "power":
    f = a * x ** b
elif fam == "log":
    f = a + b * math.log(x)
elif fam == "exp_decay":
    f = a * math.exp(-b * x)
else:
    f = a + b * x
y = f * (1 + random.Random(int(round(x * 1000)) + 20261212).gauss(0, 0.02))
st["used"] += 1
st["log"].append({"x": x, "y": round(y, 6)})
with open(BUDGET, "w", encoding="utf-8") as f2:
    json.dump(st, f2, ensure_ascii=False)
print(f"x={x} y={y:.6f} used={st['used']}/{st['max']}")
