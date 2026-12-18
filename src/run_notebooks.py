"""Chạy lần lượt các notebook 01 đến 18 (hoặc một phần) và ghi tóm tắt.

Dùng từ notebook `notebooks/run.ipynb`, hoặc từ dòng lệnh (trong thư mục code_nhom):
    python src/run_notebooks.py                      # chạy 01..18, bỏ qua notebook thiếu thư viện/GPU
    python src/run_notebooks.py --only 13 14 18      # chỉ vài notebook
    python src/run_notebooks.py --skip 05 06 07 08   # bỏ vài notebook
    python src/run_notebooks.py --quick              # một seed (142) để thử nhanh
    python src/run_notebooks.py --resume             # bỏ qua notebook đã chạy xong ở lần trước
    python src/run_notebooks.py --list               # chỉ in kế hoạch và thư viện, không chạy

Quy ước:
  * Notebook 00 (xoá kết quả) KHÔNG BAO GIỜ chạy ở đây; muốn dọn thì tự mở notebook 00.
  * Notebook gốc không bị sửa: bản đã chạy (có kết quả) ghi ở results/chay_notebook/<tên>.executed.ipynb
    (chế độ nbclient) hoặc results/chay_notebook/<tên>.log (chế độ script, khi máy không có nbclient).
  * Notebook thiếu thư viện hoặc GPU bắt buộc được ghi "bo qua" kèm lý do, không làm hỏng cả đợt.
  * Notebook lỗi: dừng notebook đó, ghi lỗi, chạy tiếp các notebook sau (trừ khi --stop-on-error).
    Mọi notebook tính toán đều chạy lại được từ chỗ dừng (kết quả ghi từng dòng trong results/raw/).
"""
import argparse
import importlib
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"
OUT_DIR = ROOT / "results" / "chay_notebook"

# (tên import, tên pip, bắt buộc?, dùng cho). Bộ kiểm tra tests/test_thu_vien.py đối chiếu bảng này với mã thật.
LIBS = [
    ("numpy", "numpy", True, "mọi notebook"),
    ("scipy", "scipy", True, "chia tập, phương pháp đường đi, thống kê"),
    ("pandas", "pandas", True, "mọi notebook"),
    ("sklearn", "scikit-learn", True, "HSE-LP (10)"),
    ("matplotlib", "matplotlib", True, "hình"),
    ("openpyxl", "openpyxl", True, "đọc, ghi xlsx (12, 14, 18)"),
    ("numba", "numba", False, "nhúng nút (04 đến 10, 15)"),
    ("gensim", "gensim==4.3.3", False, "DeepWalk, Node2vec, Struc2vec (04, 07, 08, 09, 10, 15)"),
    ("torch", "torch", False, "LINE, SDNE, GNN, GAE (05, 06, 08, 17)"),
    ("nbformat", "nbformat", False, "chạy notebook bằng nbclient"),
    ("nbclient", "nbclient", False, "chạy notebook bằng nbclient"),
    ("ipykernel", "ipykernel", False, "kernel Jupyter cho nbclient"),
]
# thư viện KHÔNG bắt buộc chung nhưng bắt buộc cho từng notebook (đã suy ra bằng phân tích import của notebook và src)
NEEDS = {"04": ["numba", "gensim"], "05": ["numba", "torch"], "06": ["numba", "torch"], "07": ["numba", "gensim"],
         "08": ["numba", "gensim", "torch"], "09": ["numba", "gensim"], "10": ["numba", "gensim", "sklearn"],
         "15": ["numba", "gensim"], "17": ["torch"]}
NEEDS_GPU = {"08"}                         # notebook 08 có assert cuda; 05, 06 chạy được trên CPU nhưng rất chậm
SLOW_ON_CPU = {"05", "06", "17"}


def library_status():
    """{tên import: phiên bản hoặc None nếu thiếu}."""
    out = {}
    for mod, _, _, _ in LIBS:
        try:
            m = importlib.import_module(mod)
            out[mod] = getattr(m, "__version__", "?")
        except Exception:                                   # noqa: BLE001 - thiếu hay hỏng đều coi là không dùng được
            out[mod] = None
    return out


def print_libraries(status=None):
    status = status or library_status()
    print(f"{'thư viện':12} {'phiên bản':12} {'bắt buộc':9} dùng cho")
    for mod, pip, req, used in LIBS:
        print(f"{mod:12} {str(status[mod] or 'THIẾU'):12} {'có' if req else 'không':9} {used}")
    missing = [pip for mod, pip, req, _ in LIBS if status[mod] is None]
    if missing:
        print("\nCài thư viện thiếu:  pip install " + " ".join(f'"{p}"' for p in missing))
    return status


def has_cuda(status):
    if not status.get("torch"):
        return False
    import torch
    return bool(torch.cuda.is_available())


def find_notebooks():
    """{'01': Path, ...} cho các notebook đánh số 01 đến 99 (bỏ 00 và run)."""
    out = {}
    for p in sorted(NB_DIR.glob("[0-9][0-9]_*.ipynb")):
        n = p.name[:2]
        if n != "00":
            out[n] = p
    return out


def plan(only=None, skip=None, status=None):
    """Danh sách (số, đường dẫn, lý do bỏ qua hoặc None)."""
    status = status or library_status()
    nbs = find_notebooks()
    only = {f"{int(x):02d}" for x in only} if only else None
    skip = {f"{int(x):02d}" for x in skip or []}
    rows = []
    for n, p in nbs.items():
        if only is not None and n not in only:
            continue
        if n in skip:
            rows.append((n, p, "do người dùng bỏ qua"))
            continue
        lack = [m for m in NEEDS.get(n, []) if not status.get(m)]
        if lack:
            rows.append((n, p, "thiếu thư viện: " + ", ".join(lack)))
        elif n in NEEDS_GPU and not has_cuda(status):
            rows.append((n, p, "cần GPU (CUDA), không thấy"))
        else:
            rows.append((n, p, None))
    return rows


# ------------------------------------------------------------------ thực thi một notebook
_DRIVER = r'''
import sys, json, builtins, traceback
import matplotlib; matplotlib.use("Agg")
import pandas as pd
def _display(x, *a, **k):
    print(x.to_string() if hasattr(x, "to_string") else x)
builtins.display = _display
g = {"__name__": "__main__"}
nb = json.load(open(sys.argv[1], encoding="utf-8"))
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] != "code":
        continue
    print(f"\n### ô {i}", flush=True)
    try:
        exec(compile("".join(c["source"]), f"ô{i}", "exec"), g)
    except Exception:
        traceback.print_exc()
        print(f"### LỖI ở ô {i}", flush=True)
        sys.exit(1)
'''


def _run_nbclient(path, out_file):
    import nbformat
    from nbclient import NotebookClient
    nb = nbformat.read(str(path), as_version=4)
    client = NotebookClient(nb, timeout=None, kernel_name="python3", resources={"metadata": {"path": str(NB_DIR)}})
    try:
        client.execute()
    finally:                                                 # ghi cả khi lỗi để xem ô nào hỏng
        nbformat.write(nb, str(out_file))


def _run_script(path, out_file):
    with open(out_file, "w", encoding="utf-8") as log:
        r = subprocess.run([sys.executable, "-c", _DRIVER, str(path)], cwd=str(NB_DIR), stdout=log, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise RuntimeError(f"notebook lỗi, xem {out_file}")


def run(only=None, skip=None, quick=False, seeds=None, resume=False, force=False, stop_on_error=False, mode="auto", verbose=True):
    """Chạy các notebook theo kế hoạch; trả về DataFrame tóm tắt (cũng ghi results/chay_notebook/tom_tat.csv)."""
    import pandas as pd
    status = library_status()
    if mode == "auto":
        mode = "nbclient" if all(status[m] for m in ("nbformat", "nbclient", "ipykernel")) else "script"
    if quick:
        os.environ["LP_SEEDS"] = "142"
    elif seeds:
        os.environ["LP_SEEDS"] = ",".join(str(s) for s in seeds)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    t_all = time.time()
    for n, path, reason in plan(only, skip, status):
        ext = "executed.ipynb" if mode == "nbclient" else "log"
        out_file = OUT_DIR / f"{path.stem}.{ext}"
        ok_file = OUT_DIR / f"{path.stem}.ok"
        row = dict(notebook=path.name, trang_thai="", giay=0.0, ghi_chu="", ket_qua=str(out_file.relative_to(ROOT)))
        if reason:
            row.update(trang_thai="bo qua", ghi_chu=reason)
        elif resume and not force and ok_file.exists():
            row.update(trang_thai="da xong (resume)", ghi_chu="bỏ qua vì đã chạy xong lần trước; dùng --force để chạy lại")
        else:
            if ok_file.exists():
                ok_file.unlink()
            if verbose:
                note = " (CPU, có thể rất chậm)" if n in SLOW_ON_CPU and not has_cuda(status) else ""
                print(f"[{time.strftime('%H:%M:%S')}] chạy {path.name}{note} ...", flush=True)
            t0 = time.time()
            try:
                (_run_nbclient if mode == "nbclient" else _run_script)(path, out_file)
                row.update(trang_thai="OK")
                ok_file.write_text(time.strftime("%Y-%m-%d %H:%M:%S"), encoding="utf-8")
            except Exception as e:                           # noqa: BLE001
                msg = f"{type(e).__name__}: {e}".splitlines()[0][:300]
                row.update(trang_thai="LOI", ghi_chu=msg)
                (OUT_DIR / f"{path.stem}.loi.txt").write_text(traceback.format_exc(), encoding="utf-8")
                if verbose:
                    print(f"   LỖI: {msg}", flush=True)
            row["giay"] = round(time.time() - t0, 1)
        rows.append(row)
        if verbose:
            print(f"   {path.name}: {row['trang_thai']} {row['ghi_chu']}", flush=True)
        if row["trang_thai"] == "LOI" and stop_on_error:
            break
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT_DIR / "tom_tat.csv", index=False, encoding="utf-8-sig")
    if verbose:
        print(f"\nTổng thời gian: {time.time() - t_all:.0f} giây | chế độ: {mode} | tóm tắt: {OUT_DIR / 'tom_tat.csv'}")
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", help="chỉ chạy các notebook này (số, ví dụ 13 14)")
    ap.add_argument("--skip", nargs="*", help="bỏ các notebook này")
    ap.add_argument("--quick", action="store_true", help="một seed (142) để thử nhanh")
    ap.add_argument("--seeds", nargs="*", type=int, help="danh sách seed (đặt LP_SEEDS)")
    ap.add_argument("--resume", action="store_true", help="bỏ qua notebook đã chạy xong")
    ap.add_argument("--force", action="store_true", help="chạy lại cả notebook đã xong")
    ap.add_argument("--stop-on-error", action="store_true")
    ap.add_argument("--mode", choices=["auto", "nbclient", "script"], default="auto")
    ap.add_argument("--list", action="store_true", help="chỉ in kế hoạch và thư viện")
    a = ap.parse_args(argv)
    if a.list:
        st = print_libraries()
        print("\nKế hoạch:")
        for n, p, why in plan(a.only, a.skip, st):
            print(f"  {p.name:36} {'sẽ chạy' if not why else 'BỎ QUA - ' + why}")
        return 0
    s = run(a.only, a.skip, a.quick, a.seeds, a.resume, a.force, a.stop_on_error, a.mode)
    print(s.to_string(index=False))
    return 1 if (s.trang_thai == "LOI").any() else 0


if __name__ == "__main__":
    sys.exit(main())
