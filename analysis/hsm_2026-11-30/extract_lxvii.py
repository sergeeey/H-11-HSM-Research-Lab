import json, pathlib
src = pathlib.Path(r"C:\Users\serge\.claude\projects\E-------------------H-11-HSM-Research-Lab\0d43b0cc-22fc-49f8-970f-1e66243dab08\tool-results\mcp-f4fc637f-156f-48d6-8f37-8ece012fc499-read_file_content-1796018349252-khgesw.txt")
t = json.loads(src.read_text(encoding="utf-8"))["fileContent"]
pathlib.Path("out/atlas_drive_copy_2026-11-30.md").write_text(t, encoding="utf-8")
i = t.find("# LXVII.")
j = t.find("\n# ", i + 5) if i >= 0 else -1
sec = t[i:j] if j > 0 else t[i:]
pathlib.Path("out/atlas_LXVII_section.md").write_text(sec, encoding="utf-8")
print("total", len(t), "LXVII at", i, "section chars", len(sec))
