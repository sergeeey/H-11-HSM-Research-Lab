"""Print compact tables from results/summary.json (no new computation)."""
import json
import sys
from pathlib import Path

d = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
keys = ["downtime", "outages", "rto_mean", "data_loss_steps", "data_lost_events",
        "trap_steps", "recovered_outage_frac", "mech_preserved_frac", "cost",
        "false_warning_frac", "compute_ms_per_step"]
for cell, v in d["cells"].items():
    row = "  ".join(f"{k}={v[k]['mean']:.3f}" for k in keys)
    print(f"{cell:28s} {row}")
print()
for cell, v in d["cells"].items():
    pd = v["paired_diff_vs_runbook"]
    s = "  ".join(f"{k}:{pd[k]['mean_diff_vs_runbook']:+.3f}±{pd[k]['ci95']:.3f}" for k in pd)
    print(f"{cell:28s} vs runbook: {s}")
