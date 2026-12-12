"""Run the functional potential scanner on the standard damage scenarios and write a report table."""
import json
from pathlib import Path

from hsm_eng.core import build_topology
from hsm_eng.scanner import scan, standard_scenarios

top = build_topology()
scen = standard_scenarios(top)
rows = []
for reorg in (False, True):
    for name, U in scen.items():
        for f in scan(top, name, U, reorg=reorg, simulate=True, seeds=20, horizon=60):
            rows.append({"reorg": reorg, "scenario": f.scenario, "capability": f.capability,
                         "status": f.status, "evidence": f.evidence})
out = Path("results_scan")
out.mkdir(exist_ok=True)
(out / "scan.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
for r in rows:
    print(f"reorg={str(r['reorg']):5s} {r['scenario']:22s} {r['capability']:24s} {r['status']}")
