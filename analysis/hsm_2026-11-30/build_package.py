"""Build the compact audit package (protocols, scripts, small tables, manifest). No raw archives.

Usage: python build_package.py
Writes ../../HSM_audit_package_2026-11-30.zip next to the project root.
"""

import hashlib
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent  # analysis/hsm_2026-11-30
PROJECT = HERE.parents[1]  # project root
VB = PROJECT / "analysis" / "van_beers_2026"
HO = PROJECT / "analysis" / "handoff_2026-11-29"
DATA_HO = PROJECT / "data" / "handoff_2026-11-29"
ZIP = PROJECT / "HSM_audit_package_2026-11-30.zip"

MAX_BYTES = 8_000_000  # no single file above this goes into the package

items = []  # (source_path, arcname)
for p in sorted(HERE.glob("PROTOCOL_*.md")):
    items.append((p, f"hsm/{p.name}"))
items.append((HERE / "RESULTS_sources.md", "hsm/RESULTS_sources.md"))
for p in sorted(HERE.glob("*.py")):
    items.append((p, f"hsm/scripts/{p.name}"))
for p in sorted((HERE / "out").glob("*")):
    if p.is_file():
        items.append((p, f"hsm/out/{p.name}"))

for p in [VB / "PROTOCOL.md", VB / "RESULTS.md", VB / "CHECKSUMS.txt"]:
    if p.exists():
        items.append((p, f"van_beers/{p.name}"))
for p in sorted((VB).glob("*.py")):
    items.append((p, f"van_beers/scripts/{p.name}"))
for p in sorted((VB / "out").glob("*")):
    if p.is_file() and p.stat().st_size <= MAX_BYTES:
        items.append((p, f"van_beers/out/{p.name}"))

items.append((HO / "SOURCES_AUDIT.md", "handoff/SOURCES_AUDIT.md"))
items.append((HO / "inspect_sources.py", "handoff/scripts/inspect_sources.py"))
# Small source inputs (public, CC/open): included for reproducibility; large ones only by MD5 in MANIFEST.
for rel in [
    "renes/functional_dataset.xlsx",
    "stroebl/experiments_meta.csv",
    "cully/41586_2015_BFnature14422_MOESM62_ESM.csv",
]:
    p = DATA_HO / rel
    if p.exists() and p.stat().st_size <= MAX_BYTES:
        items.append((p, f"inputs/{p.name}"))


def sha256(p: Path):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


manifest_lines = [
    "# MANIFEST: HSM audit package 2026-11-30",
    "",
    "Включено: протоколы, скрипты, численные таблицы, результаты, малые входные файлы.",
    "Не включено: многогигабайтные архивы Van Beers (1,5 ГБ, zip и извлечённые файлы), архив Cicoira (6,7 МБ, только MD5),",
    "архивы Stroebl TP_*.zip (не скачивались), источник Renes-архива (404; скачан только xlsx).",
    "",
    "## Внешние входы (MD5 для сверки)",
    "- Van Beers inner `flight_exp_data.zip`: 90ac9a96924572517918c7e367ba9ba6 (DOI 10.4121/308d8c70-cc88-45fb-b16a-5bd80531beef)",
    "- Cicoira/Kim `Dataset Cicoira Materials Horizons 2026.zip`: 39a8115f6f7723063f7df0f9855e1219 (Zenodo 19609901)",
    "- Stroebl `experiments_meta.csv`: 7deee52e04e011e8eb4b5bcbdd239e17 (figshare 25975315)",
    "- Renes `functional_dataset.xlsx`: f7a6d4a4ea7159b50e6b477b33c42a47 (SND 2024-297, DOI 10.57804/8ayb-xw40)",
    "- Cully MOESM62 CSV: 9cef5f712da944343ae9ba818bc73ec3 (Nature 2015, DOI 10.1038/nature14422)",
    "",
    "## Файлы пакета (SHA-256)",
]
with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
    for src, arc in items:
        z.write(src, arc)
        manifest_lines.append(f"{sha256(src)}  {arc}")
    manifest_lines += [
        "",
        "## Воспроизводимые команды (из папки analysis/hsm_2026-11-30, Python 3.13, pandas, numpy, statsmodels, scikit-learn)",
        "python renes_analysis.py <path>/functional_dataset.xlsx",
        "python analyze_cicoira_fig3.py <path>/Dataset Cicoira Materials Horizons 2026",
        "python stroebl_design.py <path>/experiments_meta.csv",
        "python analyze_cully.py <path>/41586_2015_BFnature14422_MOESM62_ESM.csv",
        "python vb_recheck.py <path>/van_beers/extracted <analysis/van_beers_2026>",
        "",
        "Van Beers первичные скрипты: analysis/van_beers_2026 (см. RESULTS.md).",
    ]
    z.writestr("MANIFEST.md", "\n".join(manifest_lines) + "\n")
print("written", ZIP, "files", len(items), "size MB", round(ZIP.stat().st_size / 1e6, 2))
