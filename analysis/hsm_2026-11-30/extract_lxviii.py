import json, pathlib, re
src = pathlib.Path(r"C:\Users\serge\.claude\projects\E-------------------H-11-HSM-Research-Lab\0d43b0cc-22fc-49f8-970f-1e66243dab08\tool-results\mcp-f4fc637f-156f-48d6-8f37-8ece012fc499-read_file_content-1796022762999-nfq8pt.txt")
t = json.loads(src.read_text(encoding="utf-8"))["fileContent"]
pathlib.Path("out/atlas_2026-11-30_full.md").write_text(t, encoding="utf-8")
heads = [(m.start(), m.group(0)[:120]) for m in re.finditer(r"^# (LX[IV]+|XIV|XXXIII|XLIX)\b.*$", t, re.M)]
for h in heads: print(h)
for key in ["ICF-L01", "ICF-L02", "ICF-L03", "Research Handoff Queue"]:
    i = t.find(key); print(key, i)
