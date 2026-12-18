"""Xếp hạng MRR / HR@K dùng chung cho mọi phương pháp.

Với mỗi cạnh dương được chọn (x, y), y được xếp hạng giữa 10 % x n nút ứng viên không phải hàng xóm của x
trong đồ thị đầy đủ (lấy đều, có hoàn lại, như calhr.py của tác giả). Mỗi truy vấn có bộ sinh số ngẫu nhiên riêng
theo (seed, tập, thứ tự) nên mọi phương pháp nhận đúng cùng một danh sách ứng viên.
SỐ TRUY VẤN GIỐNG NHAU cho mọi phương pháp (config.RANK_QUERIES), kể cả GNN, để so sánh MRR/HR công bằng.
"""
import numpy as np

import config as C
from utils import order_codes

PART_ID = {"repro_test": 0, "improve_val": 1, "improve_test": 2}    # giữ nguyên để kết quả cũ tái lập được
for _i, _p in enumerate(C.EXTRA_PROTOCOLS):
    PART_ID[f"{_p}_val"], PART_ID[f"{_p}_test"] = 10 + 2 * _i, 11 + 2 * _i
METRIC_NAMES = [f"{k}_{t}" for t in ["tb", "lq"] for k in ["MRR", "HR1", "HR5", "HR10"]]


def make_queries(pos_edges, seed, part, max_queries=None):
    """Chọn tối đa max_queries cạnh dương và hướng ngẫu nhiên (nút nguồn, nút đích)."""
    max_queries = max_queries or C.RANK_QUERIES
    rng = np.random.default_rng([seed, PART_ID[part]])
    pick = rng.choice(len(pos_edges), size=min(max_queries, len(pos_edges)), replace=False)
    queries = np.asarray(pos_edges)[pick].copy()
    flip = rng.random(len(queries)) < 0.5
    queries[flip] = queries[flip][:, ::-1]
    return queries


def candidates(full, x, y, seed, part, index, deg=None):
    """Mảng nút: phần tử đầu là đích thật y, phần còn lại là 10 % x n ứng viên âm của x."""
    n = full.shape[0]
    n_cand = int(C.RANK_CAND_FRAC * n)
    banned = np.zeros(n, dtype=bool)
    banned[full.indices[full.indptr[x]:full.indptr[x + 1]]] = True
    banned[x] = True
    if banned.all():
        raise ValueError(f"Nút {x} kề với mọi nút, không có ứng viên âm.")
    rng = np.random.default_rng([seed, PART_ID[part], index])
    p = None if deg is None else np.asarray(deg, dtype=float) / np.sum(deg)   # deg: ứng viên rút theo bậc (giao thức *_dc)
    cand = np.empty(0, dtype=np.int64)
    while len(cand) < n_cand:
        size = int(1.5 * n_cand) + 20
        extra = rng.integers(0, n, size=size) if p is None else rng.choice(n, size=size, p=p)
        cand = np.concatenate([cand, extra[~banned[extra]]])
    return np.concatenate([[y], cand[:n_cand]]).astype(np.int64)


def candidate_pairs(full, queries, seed, part, deg=None):
    """Ghép mọi truy vấn thành một mảng cặp (nút nguồn, ứng viên); mỗi khối có độ dài `block`, phần tử đầu là đích thật."""
    blocks = [candidates(full, x, y, seed, part, i, deg) for i, (x, y) in enumerate(queries)]
    block = len(blocks[0])
    pairs = np.column_stack([np.repeat(queries[:, 0], block), np.concatenate(blocks)]).astype(np.int64)
    return pairs, block


def rank_metrics(scores, block):
    """8 giá trị theo METRIC_NAMES, trung bình trên mọi truy vấn.

    _tb: điểm bằng nhau lấy hạng trung bình (dùng trong báo cáo); _lq: hạng lạc quan.
    """
    S = order_codes(scores).reshape(-1, block)
    greater = (S[:, 1:] > S[:, [0]]).sum(1)
    equal = (S[:, 1:] == S[:, [0]]).sum(1)
    out = []
    for r in (1 + greater + equal / 2, 1 + greater):
        out += [np.mean(1 / r), np.mean(r <= 1), np.mean(r <= 5), np.mean(r <= 10)]
    return dict(zip(METRIC_NAMES, out))
