"""Gộp và tóm tắt kết quả thô của mọi notebook."""
import numpy as np
import pandas as pd

import config as C

METRICS = ["AUC", "AUC_dudieukien", "AUC_kho", "AUC_kho_dudieukien", "MRR_tb", "HR1_tb", "HR5_tb", "HR10_tb"]


def load_raw():
    """Đọc mọi results/raw/*.csv; trả về các dòng OK của test."""
    parts = [pd.read_csv(f, encoding="utf-8-sig") for f in sorted(C.RAWRES.glob("*.csv"))]
    if not parts:
        return pd.DataFrame()
    d = pd.concat(parts, ignore_index=True)
    d = d[d.trang_thai == "OK"].drop_duplicates(subset=["ky_hieu", "giao_thuc", "tap", "seed", "phuong_phap"], keep="last")
    return d


def summarize(d, protocol="improve", metric="AUC", nets=None):
    """Bảng (phương pháp x mạng) trung bình trên các seed, sắp theo thứ tự nhóm trong config.ORDER."""
    x = d[d.giao_thuc == protocol]
    t = x.pivot_table(index="phuong_phap", columns="ky_hieu", values=metric, aggfunc="mean")
    t = t.reindex([m for m in C.ORDER if m in t.index] + [m for m in t.index if m not in C.ORDER])
    return t[[c for c in (nets or C.CODES) if c in t.columns]]


def mean_std(d, protocol="improve", metric="AUC"):
    x = d[d.giao_thuc == protocol]
    g = x.groupby(["phuong_phap", "ky_hieu"])[metric]
    return pd.DataFrame({"tb": g.mean(), "do_lech": g.std()}).unstack("ky_hieu")


def show_tables(d, protocol="improve", metrics=("AUC", "AUC_dudieukien", "MRR_tb"), show=print):
    """In bảng (phương pháp x mạng) của từng chỉ số; notebook truyền display vào `show`."""
    d = d[d.trang_thai == "OK"]
    for metric in metrics:
        print(f"\n{metric} - {protocol}")
        show(summarize(d, protocol, metric))


def seed_table(d, protocol, metric="AUC"):
    """Bảng (phương pháp, mạng) x seed của một chỉ số."""
    return d[d.giao_thuc == protocol].pivot_table(index=["phuong_phap", "ky_hieu"], columns="seed", values=metric)


def paired_drop(d, a, b, metric="AUC", n_boot=2000, seed=0):
    """Hiệu chỉ số giao thức a trừ giao thức b theo từng (phương pháp, mạng), ghép theo seed.

    `giam` = trung bình hiệu; ci_lo, ci_hi = khoảng 95 % bootstrap THEO SEED (chỉ vài seed nên khoảng rộng, chỉ để nhìn xu hướng).
    """
    x, y = seed_table(d, a, metric), seed_table(d, b, metric)
    idx, cols = x.index.intersection(y.index), x.columns.intersection(y.columns)
    diff = x.loc[idx, cols] - y.loc[idx, cols]
    rng = np.random.default_rng(seed)
    out = []
    for (method, net), row in diff.iterrows():
        v = row.dropna().to_numpy()
        if len(v):
            bs = rng.choice(v, size=(n_boot, len(v))).mean(1)
            out.append(dict(phuong_phap=method, ky_hieu=net, giam=v.mean(), ci_lo=np.percentile(bs, 2.5),
                            ci_hi=np.percentile(bs, 97.5), n_seed=len(v)))
    out = pd.DataFrame(out)
    if len(out):
        out["khac_0"] = (out.ci_lo > 0) | (out.ci_hi < 0)
    return out
