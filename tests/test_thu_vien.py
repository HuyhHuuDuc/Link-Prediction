"""Đối chiếu bảng thư viện của src/run_notebooks.py với mã thật: mọi thư viện ngoài chuẩn được import trong src/ và
notebooks/ đều phải có trong LIBS (và ngược lại, trừ thư viện chỉ phục vụ chạy notebook).

Chạy: python -I tests/test_thu_vien.py   (từ thư mục code_nhom)
"""
import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import run_notebooks as rn

std = set(sys.stdlib_module_names)
local = {p.stem for p in (ROOT / "src").glob("*.py")}
found = {}


def scan(src, label):
    for n in ast.walk(ast.parse(src)):
        mods = []
        if isinstance(n, ast.Import):
            mods = [a.name.split(".")[0] for a in n.names]
        elif isinstance(n, ast.ImportFrom) and n.level == 0 and n.module:
            mods = [n.module.split(".")[0]]
        for m in mods:
            if m not in std and m not in local:
                found.setdefault(m, set()).add(label)


for f in (ROOT / "src").glob("*.py"):
    scan(f.read_text(encoding="utf-8"), f.name)
for f in (ROOT / "notebooks").glob("*.ipynb"):
    nb = json.loads(f.read_text(encoding="utf-8"))
    scan("\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"), f.name[:2])

declared = {m for m, _, _, _ in rn.LIBS}
runner_only = {"nbformat", "nbclient", "ipykernel"}
missing = sorted(set(found) - declared)
unused = sorted(declared - set(found) - runner_only)
# openpyxl được pandas gọi ngầm (to_excel, read_excel) nên không có import trực tiếp trong mã
unused = [m for m in unused if m != "openpyxl"]
assert not missing, f"Thư viện dùng trong mã nhưng thiếu trong LIBS: {missing}"
assert not unused, f"Thư viện trong LIBS nhưng mã không dùng: {unused}"
bad = [m for lst in rn.NEEDS.values() for m in lst if m not in declared]
assert not bad, f"NEEDS tham chiếu thư viện không có trong LIBS: {bad}"
print("ĐẠT: LIBS khớp với mã.", "Thư viện ngoài chuẩn trong mã:", sorted(found))
