"""Stage 1b: metadata audit: flight log <-> FIDINFO mapping, mode/mass/location, unit plausibility.

Reads only. Usage: python audit_meta.py <extracted_root>
"""

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(sys.argv[1])
OUT = Path(__file__).parent / "out"
OUT.mkdir(parents=True, exist_ok=True)

for drone, folder, prefix in [
    ("dragonfly", "flight_dragonfly_exp", "DragonFly"),
    ("hoverfly", "flight_hoverfly_exp", "HoverFly"),
]:
    base = ROOT / folder
    fl = pd.read_csv(base / f"{prefix}_file_log.csv")
    fl.columns = [c.strip() for c in fl.columns]
    fid = json.loads((base / "FIDINFO.json").read_text(encoding="utf-8"))
    fid_df = (
        pd.DataFrame.from_dict(fid, orient="index").reset_index().rename(columns={"index": "FID"})
    )
    fid_df.to_csv(OUT / f"fidinfo_{drone}.csv", index=False)

    print(f"== {drone}")
    print("file_log columns:", list(fl.columns)[:12], "...")
    print("FIDINFO keys:", len(fid), "| file_log rows:", len(fl))
    print(
        "Flight ID unique:",
        fl["Flight ID"].nunique(),
        "min/max",
        fl["Flight ID"].min(),
        fl["Flight ID"].max(),
    )
    for col in ["Mode", "Indoor or Outdoor", "Flight controller", "Batteries", "Mass", "LOC Type"]:
        if col in fl.columns:
            print(f"{col}:", fl[col].value_counts(dropna=False).head(8).to_dict())
    # FID naming check: FIDINFO FID0001 <-> Flight ID 1 ?
    fl["FID_from_flight_id"] = fl["Flight ID"].map(lambda x: f"FID{int(x):04d}")
    matched = fl["FID_from_flight_id"].isin(fid.keys()).sum()
    print("file_log Flight ID -> FIDINFO key matches:", matched, "of", len(fl))
    print(
        "damage categories:", pd.Series([v["dmg"] for v in fid.values()]).value_counts().to_dict()
    )
    print("locations:", pd.Series([v["location"] for v in fid.values()]).value_counts().to_dict())
    fl.to_csv(OUT / f"file_log_{drone}.csv", index=False)
    print()
