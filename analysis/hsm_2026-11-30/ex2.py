import pathlib
t = pathlib.Path("out/atlas_2026-11-30_full.md").read_text(encoding="utf-8")
i = t.find("# LXVIII.")
print(t[i:i+9000])
