"""Phần bổ sung: Average Precision, Precision@K và Node2vec + hồi quy logistic (notebook 19, bản Kaggle).

Chạy TĂNG DẦN, không chạy lại thực nghiệm cũ:
  1. Node2vec-LR: dùng lại nhúng Node2vec đã lưu ở embeddings/, chỉ huấn luyện bộ phân loại trên cặp xác thực.
     Ghi results/raw/19_node2vec_lr.csv (AUC, HR@K, MRR như mọi phương pháp khác) và scores/Node2vec-LR/.
  2. Tạo lại tệp điểm bị thiếu của phương pháp rẻ (CN, AA, Katz, ACT...), kiểm tra AUC khớp với kết quả đã ghi.
  3. AP và Precision@K: đọc điểm từng cặp đã lưu ở scores/<phương pháp>/ cùng tệp chia data/splits/ (cùng seed,
     cùng cạnh âm), không chấm lại phương pháp nào. Ghi results/19_AP_PatK.csv (từng lần chạy),
     results/19_*_tb.csv (trung bình theo seed) và results/19_bang_bo_sung.xlsx.

Dòng lệnh (từ thư mục Thuc_nghiem_SNA):
    python src/bo_sung.py                 # cả hai bước
    python src/bo_sung.py --chi-do-do     # chỉ bước 2
    python src/bo_sung.py --bo-qua-lr     # như trên
"""
import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C          # noqa: E402
import metrics              # noqa: E402
from splits import split_path   # noqa: E402

LR_PROTOCOLS = ("improve", "improve_dc", "improve_mst", "improve_mst_dc")
NEW_METRICS = ["AP", "P_at_100", "P_at_R", "AP_kho"]
OUT_RUNS = "19_AP_PatK.csv"
_NAME = re.compile(r"^(?P<net>.+?)_(?P<protocol>" + "|".join(sorted(C.PROTOCOL_SPEC, key=len, reverse=True))
                   + r")_test_seed(?P<seed>\d+)\.npy$")


def run_node2vec_lr(networks=None, protocols=LR_PROTOCOLS, seeds=None):
    import emb_classifier
    import runner
    missing = [f"{net.name} {p} {s}" for net in (networks or C.NETWORKS) for p in protocols for s in (seeds or C.SEEDS)
               if not (C.EMB / f"{net.name}_Node2vec_{C.train_family(p)}_seed{s}.npy").exists()]
    if missing:
        print(f"Thiếu {len(missing)} tệp nhúng Node2vec, sẽ học lại (cần numba, gensim): {missing[:5]}...")
    return runner.run([("Node2vec-LR", emb_classifier.builder("Node2vec"))], networks or C.NETWORKS,
                      "19_node2vec_lr.csv", seeds=seeds, protocols=protocols)


def _cheap_builder(name):
    """Hàm dựng (A -> phương pháp) của các phương pháp rẻ, tất định, để tạo lại tệp điểm bị thiếu."""
    import local_methods
    import null_methods
    import path_methods
    if name in local_methods.NAMES:
        return lambda A: local_methods.Heuristic(A, name)
    if name.startswith("Katz_"):
        return lambda A: path_methods.Katz(A, float(name.split("_")[1]))
    if name == "LPI":
        return lambda A: path_methods.LPI(A, C.LPI_EPS)
    if name == "ACT":
        return lambda A: path_methods.ACT(A)
    if name in null_methods.NAMES:
        return lambda A: null_methods.DegreeNull(A, null_methods.NAMES[name])
    return None


def fill_missing_scores(check=True):
    """Tạo lại tệp scores/ bị thiếu cho các phương pháp rẻ và tất định (CN, AA, Jaccard, Salton, RA, PA, LPI, Katz, ACT,
    Null_*), dựa trên các dòng đã có trong results/raw (không ghi thêm dòng nào). Phương pháp có huấn luyện ngẫu nhiên
    (MF, nhúng, GNN, HSE, GAE) không tạo lại được y hệt nên chỉ được liệt kê.
    check=True: so AUC của điểm tạo lại với AUC đã ghi để chắc chắn khớp."""
    import report
    import runner
    from data import load_graph, train_graph
    raw = report.load_raw()
    if raw.empty:
        return pd.DataFrame()
    names = {n.code: n.name for n in C.NETWORKS}
    raw = raw[raw.ky_hieu.isin(names)]
    rows, graphs = [], {}
    for r in raw.itertuples():
        f = runner.score_path(r.phuong_phap, names[r.ky_hieu], r.giao_thuc, int(r.seed))
        if f.exists():
            continue
        build = _cheap_builder(r.phuong_phap)
        row = dict(ky_hieu=r.ky_hieu, giao_thuc=r.giao_thuc, seed=int(r.seed), phuong_phap=r.phuong_phap)
        if build is None:
            rows.append({**row, "ket_qua": "thiếu, không tạo lại được (phương pháp có huấn luyện ngẫu nhiên)"})
            continue
        z = np.load(split_path(names[r.ky_hieu], r.giao_thuc, int(r.seed)))
        if r.ky_hieu not in graphs:
            graphs[r.ky_hieu] = load_graph(names[r.ky_hieu]).shape[0]
        A = train_graph(z["train"], graphs[r.ky_hieu])
        pairs, _, n_pos, n_neg, n_hard = metrics.pair_layout(z)
        s = runner.score_in_chunks(build(A), pairs)
        auc = metrics.auc(np.r_[np.ones(n_pos), np.zeros(n_neg)], s[:n_pos + n_neg])
        ok = (not check) or abs(auc - r.AUC) < 1e-9
        if ok:
            f.parent.mkdir(parents=True, exist_ok=True)
            np.save(f, s)
        rows.append({**row, "ket_qua": "đã tạo lại" if ok else f"KHÔNG khớp AUC ({auc:.6f} khác {r.AUC:.6f}), không lưu"})
    out = pd.DataFrame(rows)
    if len(out):
        out.to_csv(C.RESULTS / "19_tao_lai_diem.csv", index=False, encoding="utf-8-sig")
    return out


def _layout(net_name, protocol, seed, cache):
    key = (net_name, protocol, seed)
    if key not in cache:
        z = np.load(split_path(net_name, protocol, seed))
        cache[key] = (len(z["test_pos"]), len(z["test_neg"]), len(z["test_hard"]))
    return cache[key]


def compute_from_scores(methods=None, protocols=None):
    """AP, Precision@K của mọi tệp điểm đã lưu. Bỏ qua tệp có độ dài không khớp tệp chia (ghi vào cột ghi_chu)."""
    code = {n.name: n.code for n in C.NETWORKS}
    rows, cache = [], {}
    dirs = sorted(p for p in C.SCORES.iterdir() if p.is_dir()) if C.SCORES.exists() else []
    for d in dirs:
        if methods and d.name not in methods:
            continue
        for f in sorted(d.glob("*_test_seed*.npy")):
            m = _NAME.match(f.name)
            if not m or m["net"] not in code or (protocols and m["protocol"] not in protocols):
                continue
            seed = int(m["seed"])
            row = dict(ky_hieu=code[m["net"]], giao_thuc=m["protocol"], tap="test", seed=seed, phuong_phap=d.name)
            try:
                n_pos, n_neg, n_hard = _layout(m["net"], m["protocol"], seed, cache)
            except FileNotFoundError:
                rows.append({**row, "ghi_chu": "thiếu tệp chia"})
                continue
            s = np.load(f)
            if len(s) != n_pos + n_neg + n_hard:
                rows.append({**row, "ghi_chu": f"độ dài điểm {len(s)} khác {n_pos + n_neg + n_hard}"})
                continue
            row.update(metrics.extra_metrics(s, n_pos, n_neg, n_hard))
            row["ghi_chu"] = ""
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(C.RESULTS / OUT_RUNS, index=False, encoding="utf-8-sig")
    return out


def mean_table(d, protocol, metric):
    """(phương pháp x mạng) trung bình theo seed, thêm cột TB (trung bình không trọng số 4 mạng) và số seed."""
    x = d[(d.giao_thuc == protocol) & d[metric].notna()]
    t = x.pivot_table(index="phuong_phap", columns="ky_hieu", values=metric, aggfunc="mean")
    t = t.reindex([m for m in C.ORDER if m in t.index] + [m for m in t.index if m not in C.ORDER])
    t = t[[c for c in C.CODES if c in t.columns]]
    t["TB"] = t.mean(axis=1, skipna=False)
    t["so_seed_it_nhat"] = x.groupby(["phuong_phap", "ky_hieu"]).seed.nunique().unstack().min(axis=1)
    return t


def summarize(d, protocols=("improve", "improve_dc", "repro", "repro_dc", "improve_mst", "improve_mst_dc")):
    d = d[d.get("ghi_chu", "").fillna("") == ""] if "ghi_chu" in d else d
    tables = {}
    for metric in NEW_METRICS:
        parts = []
        for p in protocols:
            if (d.giao_thuc == p).any():
                t = mean_table(d, p, metric)
                tables[(metric, p)] = t
                parts.append(t.TB.rename(p))
        if parts:
            pd.concat(parts, axis=1).to_csv(C.RESULTS / f"19_{metric}_tb.csv", encoding="utf-8-sig")
    with pd.ExcelWriter(C.RESULTS / "19_bang_bo_sung.xlsx") as xw:
        for (metric, p), t in tables.items():
            t.round(4).to_excel(xw, sheet_name=f"{metric}_{p}"[:31])
    return tables


def lr_vs_cosine():
    """So Node2vec-LR với Node2vec (cosine) và vài mốc: AUC từng mạng, trung bình 4 mạng của AUC, MRR, HR@10."""
    import report
    raw = report.load_raw()
    if raw.empty or "Node2vec-LR" not in set(raw.phuong_phap):
        return pd.DataFrame()
    x = raw[raw.phuong_phap.isin(["Node2vec", "Node2vec-LR", "VERSE", "CN", "RA", "HSE-v2"])
            & raw.giao_thuc.isin(LR_PROTOCOLS)]
    g = x.groupby(["giao_thuc", "phuong_phap", "ky_hieu"])[["AUC", "MRR_tb", "HR10_tb"]].mean()
    t = g.AUC.unstack("ky_hieu")
    t = t[[c for c in C.CODES if c in t.columns]].add_prefix("AUC_")
    tb = g.groupby(level=[0, 1]).mean().add_suffix("_TB4mang")
    t = t.join(tb).round(4)
    t.to_csv(C.RESULTS / "19_node2vec_lr_so_sanh.csv", encoding="utf-8-sig")
    return t


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chi-do-do", "--bo-qua-lr", dest="skip_lr", action="store_true",
                    help="không chạy Node2vec-LR, chỉ tính AP và Precision@K từ điểm đã lưu")
    a = ap.parse_args(argv)
    C.ensure_dirs()
    t0 = time.time()
    if not a.skip_lr:
        print("== Bước 1: Node2vec + hồi quy logistic")
        run_node2vec_lr()
        print(lr_vs_cosine())
    print("== Bước 2a: tạo lại tệp điểm bị thiếu (phương pháp rẻ, tất định)")
    filled = fill_missing_scores()
    print(filled.ket_qua.value_counts() if len(filled) else "không thiếu tệp nào")
    print("== Bước 2b: AP và Precision@K từ điểm đã lưu")
    d = compute_from_scores()
    bad = d[d.ghi_chu.fillna("") != ""] if "ghi_chu" in d else d.iloc[:0]
    print(f"{len(d)} tệp điểm, {len(bad)} tệp bỏ qua")
    tables = summarize(d)
    for p in ("improve", "improve_dc"):
        if ("AP", p) in tables:
            print(f"\nAP - {p}\n", tables[("AP", p)].round(3).to_string())
    print(f"\nXong sau {time.time() - t0:.0f} giây. Kết quả trong {C.RESULTS}")


if __name__ == "__main__":
    main()
