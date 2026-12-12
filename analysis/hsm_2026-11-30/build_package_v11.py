"""Build the v3 audit package: revised protocols, all scripts, numerical outputs, small source inputs, manifest.

No multi-GB archives: Van Beers raw archive (1.5 GB) and Stroebl per-cell archives (2 GB) are NOT included;
they are listed by MD5/figshare id in MANIFEST.md, with their derived tables included instead.
Usage: python build_package_v6.py
Writes ../../HSM_audit_package_v11_2026-11-30.zip
"""

import hashlib
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
VB = PROJECT / "analysis" / "van_beers_2026"
DATA = PROJECT / "data"
ZIP = PROJECT / "HSM_audit_package_v11_2026-11-30.zip"
SMALL = 8_000_000

items = []
for p in sorted(HERE.glob("*.md")):
    items.append((p, f"hsm/{p.name}"))
for p in sorted(HERE.glob("*.py")):
    items.append((p, f"hsm/scripts/{p.name}"))
for p in sorted((HERE / "out").glob("*")):
    if p.is_file() and p.stat().st_size <= SMALL:
        items.append((p, f"hsm/out/{p.name}"))

for p in [VB / "PROTOCOL.md", VB / "RESULTS.md", VB / "CHECKSUMS.txt"]:
    if p.exists():
        items.append((p, f"van_beers/{p.name}"))
for p in sorted(VB.glob("*.py")):
    items.append((p, f"van_beers/scripts/{p.name}"))
for p in sorted((HERE / "out" / "fragments_v2").glob("*")):
    items.append((p, f"hsm/out/fragments_v2/{p.name}"))
for p in sorted((HERE / "out" / "fragments").glob("*")):
    items.append((p, f"hsm/out/fragments/{p.name}"))
for p in sorted((VB / "out").glob("*")):
    if p.is_file() and p.stat().st_size <= SMALL:
        items.append((p, f"van_beers/out/{p.name}"))
items.append((PROJECT / "HSM_LXI_check_2026-11-29.md", "hsm/HSM_LXI_check_2026-11-29.md"))

# small primary inputs (public)
inputs = [
    (
        DATA / "handoff_2026-11-29/renes/functional_dataset.xlsx",
        "inputs/renes/functional_dataset.xlsx",
    ),
    (
        DATA / "handoff_2026-11-29/stroebl/experiments_meta.csv",
        "inputs/stroebl/experiments_meta.csv",
    ),
    (
        DATA / "handoff_2026-11-29/cully/41586_2015_BFnature14422_MOESM62_ESM.csv",
        "inputs/cully/MOESM62_ESM.csv",
    ),
    (DATA / "handoff_2026-11-29/cully/moesm/MOESM63.csv", "inputs/cully/MOESM63_ESM.csv"),
]
fig3 = (
    DATA / "handoff_2026-11-29/cicoira/extracted/Dataset Cicoira Materials Horizons 2026/Figure 3"
)
for name in ["Fig 3a.txt", "Fig 3b.txt"]:
    inputs.append((fig3 / name, f"inputs/cicoira/{name.replace(' ', '_')}"))
for src, arc in inputs:
    if src.exists() and src.stat().st_size <= SMALL:
        items.append((src, arc))


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


manifest = [
    "# MANIFEST — HSM audit package v11 (2026-11-30)",
    "",
    "Включено: протоколы (исходные и ревизии), журнал ревизий (REVISIONS_LXIV.md), все скрипты,",
    "численные таблицы (out/), малые первичные входы, контрольные суммы.",
    "",
    "Не включено (многогигабайтные или не нужные для воспроизведения):",
    "- Van Beers `flight_exp_data.zip` 1 518 962 609 Б; внешний архив 1 518 968 469 Б. Вход: MD5 90ac9a96924572517918c7e367ba9ba6 (DOI 10.4121/308d8c70-cc88-45fb-b16a-5bd80531beef).",
    "- Stroebl калибровочные архивы `TP_k*.zip` (132 шт., 2,04 ГБ, figshare 25975315). Производные таблицы — в out/ (stroebl_rev2_cells.csv). Индекс id/MD5 — см. ниже.",
    "- Cicoira `Dataset Cicoira Materials Horizons 2026.zip` 6 763 468 Б, MD5 39a8115f6f7723063f7df0f9855e1219 (Zenodo 19609901). Включены только Fig 3a/3b.",
    "- Renes: прямой архив 2024-297 — не скачивался отдельно; включён xlsx (MD5 f7a6d4a4ea7159b50e6b477b33c42a47).",
    "",
    "Порядок воспроизведения (из analysis/hsm_2026-11-30):",
    "1. python stroebl_lvii_rev2.py <data/handoff_2026-11-29/stroebl>  -> out/stroebl_rev2_cells.csv (нужны kid/*.zip)",
    "2. python stroebl_pfp_rev2_analysis.py   -> out/stroebl_rev2_analysis.txt",
    "3. python stroebl_position_check.py <data/handoff_2026-11-29/stroebl>",
    "4. python renes_analysis_rev2.py <functional_dataset.xlsx>",
    "5. python analyze_cicoira_fig3_rev2.py <Dataset Cicoira folder>",
    "6. python analyze_cully_arm.py <MOESM63.csv>",
    "7. python vb_h2_prospective.py <analysis/van_beers_2026>",
    "8. python vb_recheck.py <van_beers extracted> <analysis/van_beers_2026>   (нужен raw, не в пакете)",
    "",
    "## Файлы пакета (SHA-256)",
]
with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
    for src, arc in items:
        z.write(src, arc)
        manifest.append(f"{sha256(src)}  {arc}")
    z.writestr("MANIFEST.md", "\n".join(manifest) + "\n")
print("written", ZIP, "files", len(items), "size MB", round(ZIP.stat().st_size / 1e6, 2))
