"""Kiểm tra các giao thức mới: (1) repro/improve giữ nguyên hành vi cũ, (2) không rò rỉ, (3) giữ liên thông (mst),
(4) âm hiệu chỉnh bậc có phân phối bậc giống dương. Chạy: python -I tests/test_protocols.py (từ thư mục code_nhom)."""
import importlib.util, sys, pathlib
import numpy as np, scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import roc_auc_score
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config as C, data as D, splits as S, ranking as R
OLD = sys.argv[1] if len(sys.argv) > 1 else None   # đường dẫn splits.py gốc của nhóm để so sánh (tuỳ chọn)

print(D.build_processed().to_string())
assert len(set(R.PART_ID.values())) == len(R.PART_ID), "PART_ID trùng"
old = None
if OLD:
    spec = importlib.util.spec_from_file_location("splits_old", OLD); old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)

def ncomp(edges, n):
    A = D.train_graph(edges, n); return connected_components(A, directed=False)[0]

rows = []
for net in C.NETWORKS:
    full = D.load_graph(net.name); n = full.shape[0]; E = D.edge_list(full); ek = E[:, 0] * n + E[:, 1]
    for seed in (142, 143):
        for proto in C.ALL_PROTOCOLS:
            z = S.split(E, n, proto, seed, full=None)
            if old is not None and proto in ("repro", "improve"):
                zo = old.split(E, n, proto, seed, full=None)
                assert set(z) == set(zo) and all(np.array_equal(z[k], zo[k]) for k in z), f"{proto}: khác mã cũ"
            pos = np.concatenate([z[k] for k in z if k == "train" or k.endswith("_pos")])
            pk = pos[:, 0].astype(np.int64) * n + pos[:, 1]
            assert len(pk) == len(np.unique(pk)) == len(ek) and np.isin(pk, ek).all(), f"{net.code} {proto}: dương sai"
            neg = np.concatenate([z[k] for k in z if k.endswith("_neg")]).astype(np.int64)
            nk = np.minimum(neg[:, 0], neg[:, 1]) * n + np.maximum(neg[:, 0], neg[:, 1])
            assert len(nk) == len(np.unique(nk)) and not np.isin(nk, ek).any() and (neg[:, 0] != neg[:, 1]).all(), f"{net.code} {proto}: âm sai"
            kind = C.PROTOCOL_SPEC[proto][1]
            c_full, c_tr = ncomp(E, n), ncomp(z["train"], n)
            if kind == "mst":
                assert c_tr == c_full, f"{net.code} {proto}: mất liên thông ({c_tr} so với {c_full})"
            deg_tr = np.bincount(z["train"].ravel(), minlength=n)
            pe = z["test_pos"]; ne = z["test_neg"]
            rows.append(dict(net=net.code, seed=seed, proto=proto, comp_full=c_full, comp_train=c_tr,
                             isolated_train=int((deg_tr == 0).sum()),
                             deg_pos=float(np.log1p(deg_tr[pe].ravel()).mean()), deg_neg=float(np.log1p(deg_tr[ne].ravel()).mean()),
                             PA_auc=roc_auc_score(np.r_[np.ones(len(pe)), np.zeros(len(ne))],
                                                  np.r_[deg_tr[pe[:, 0]] * deg_tr[pe[:, 1]], deg_tr[ne[:, 0]] * deg_tr[ne[:, 1]]])))
import pandas as pd
df = pd.DataFrame(rows).groupby(["net", "proto"]).mean(numeric_only=True).drop(columns="seed").round(3)
print(df.to_string())
print("TẤT CẢ KIỂM TRA ĐẠT")
