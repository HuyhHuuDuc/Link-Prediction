"""Chia cạnh, lấy mẫu cạnh âm (đều và "khó"), kiểm tra rò rỉ và điều kiện đánh giá.

repro  : 90 % huấn luyện, 10 % kiểm tra (mục 4.2 của bài báo).
improve: 80 % huấn luyện, 10 % xác thực, 10 % kiểm tra.
Cạnh âm đều: cặp khác nhau KHÔNG kề trong đồ thị đầy đủ, lấy đều, không lặp, số lượng bằng cạnh dương;
âm xác thực và âm kiểm tra không giao nhau.
Cạnh âm khó: (u, w) với w cách u đúng 2 bước trong đồ thị huấn luyện (không kề u trong đồ thị đầy đủ).
Không ép đồ thị huấn luyện liên thông (giống DivideNet.m của tác giả, nơi đoạn kiểm tra liên thông đã bị tắt),
trừ các giao thức "*_mst" (xem config.PROTOCOL_SPEC). Các giao thức "*_dc" lấy âm hiệu chỉnh bậc (ICML 2025).
"""
import math

import numpy as np
import scipy.sparse as sp

import config as C
from data import edge_list, load_graph, train_graph


def sample_non_edges(edge_keys, n, k, rng):
    chosen = np.empty(0, dtype=np.int64)
    while len(chosen) < k:
        u = rng.integers(0, n, size=int(1.2 * (k - len(chosen))) + 10)
        v = rng.integers(0, n, size=len(u))
        lo, hi = np.minimum(u, v), np.maximum(u, v)
        keys = (lo * n + hi)[lo != hi]
        keys = keys[~np.isin(keys, edge_keys)]
        chosen = np.concatenate([chosen, keys])
        _, first = np.unique(chosen, return_index=True)
        chosen = chosen[np.sort(first)]
    chosen = chosen[:k]
    return np.column_stack([chosen // n, chosen % n]).astype(np.int32)


def sample_non_edges_dc(edge_keys, n, k, rng, deg, max_rounds=500):
    """Cạnh âm hiệu chỉnh bậc (Aiyappa và cộng sự 2025, Algorithm 1): hai đầu mút rút độc lập theo xác suất tỉ lệ với
    `deg` (bậc trong đồ thị HUẤN LUYỆN), loại tự vòng, cạnh thật (cả train, val, test) và cặp trùng."""
    p = np.asarray(deg, dtype=float)
    p = p / p.sum()
    chosen = np.empty(0, dtype=np.int64)
    for _ in range(max_rounds):
        if len(chosen) >= k:
            break
        size = int(1.5 * (k - len(chosen))) + 10
        u = rng.choice(n, size=size, p=p)
        v = rng.choice(n, size=size, p=p)
        lo, hi = np.minimum(u, v), np.maximum(u, v)
        keys = (lo * n + hi)[lo != hi]
        keys = keys[~np.isin(keys, edge_keys)]
        chosen = np.concatenate([chosen, keys])
        _, first = np.unique(chosen, return_index=True)
        chosen = chosen[np.sort(first)]
    if len(chosen) < k:
        raise RuntimeError(f"Không lấy đủ {k} cạnh âm hiệu chỉnh bậc sau {max_rounds} vòng (có {len(chosen)})")
    chosen = chosen[:k]
    return np.column_stack([chosen // n, chosen % n]).astype(np.int32)


def spanning_tree_mask(edges, n, rng):
    """Mảng bool: True với cạnh thuộc một cây khung (rừng khung) ngẫu nhiên. Cạnh này không bao giờ bị lấy làm val/test."""
    from scipy.sparse import csgraph
    w = rng.random(len(edges)) + 0.5
    W = sp.csr_matrix((w, (edges[:, 0], edges[:, 1])), shape=(n, n))
    T = csgraph.minimum_spanning_tree(W).tocoo()
    tree = np.minimum(T.row, T.col).astype(np.int64) * n + np.maximum(T.row, T.col)
    return np.isin(edges[:, 0].astype(np.int64) * n + edges[:, 1], tree)


def hard_negatives(A_train, full, pos, seed):
    """Mỗi cạnh dương (u, v) nhận một cặp (u, w), w cách u đúng 2 bước trong đồ thị huấn luyện và không kề u
    trong đồ thị đầy đủ. Không tìm được w thì lấy w ngẫu nhiên. Trả về (cặp âm khó, tỉ lệ phải lấy ngẫu nhiên)."""
    rng = np.random.default_rng(seed + C.HARD_SEED_SHIFT)
    n = full.shape[0]
    ip, ix = A_train.indptr, A_train.indices
    out = np.empty((len(pos), 2), dtype=np.int32)
    fallback = 0
    for i, (u, v) in enumerate(pos):
        if i % 2:                       # luân phiên lấy hai đầu làm gốc
            u, v = v, u
        banned = full.indices[full.indptr[u]:full.indptr[u + 1]]
        w = -1
        first = ix[ip[u]:ip[u + 1]]
        for _ in range(30 if len(first) else 0):
            m = first[rng.integers(len(first))]
            if ip[m + 1] == ip[m]:
                continue
            cand = ix[rng.integers(ip[m], ip[m + 1])]
            if cand != u and cand != v and cand not in banned:
                w = cand
                break
        if w < 0:
            fallback += 1
            while True:
                w = rng.integers(n)
                if w != u and w != v and w not in banned:
                    break
        out[i] = (u, w)
    return out, fallback / max(1, len(pos))


def split(edges, n, protocol, seed, full=None):
    """Chia cạnh theo C.PROTOCOL_SPEC[protocol]. Với "repro" và "improve" cho đúng kết quả của mã cũ."""
    has_val, kind, neg_kind = C.PROTOCOL_SPEC[protocol]
    rng = np.random.default_rng(seed)
    m = len(edges)
    k = math.ceil(C.TEST_FRAC * m)
    n_out = 2 * k if has_val else k
    keys = edges[:, 0] * n + edges[:, 1]
    if kind == "mst":
        free = np.flatnonzero(~spanning_tree_mask(edges, n, rng))
        if len(free) < n_out:
            raise ValueError(f"Không đủ cạnh ngoài cây khung ({len(free)}) cho {n_out} cạnh val/test")
        out_idx = rng.permutation(free)[:n_out]
        held = edges[out_idx]
        train = edges[np.setdiff1d(np.arange(m), out_idx)]
    else:
        perm = rng.permutation(m)
        held = edges[perm[:n_out]]
        train = edges[perm[n_out:]]
    test = held[:k]
    val = held[k:2 * k] if has_val else None
    deg = np.bincount(train.ravel(), minlength=n)   # bậc trong đồ thị huấn luyện (chỉ dùng cho âm hiệu chỉnh bậc)
    sampler = (lambda kk: sample_non_edges_dc(keys, n, kk, rng, deg)) if neg_kind == "dc" else \
              (lambda kk: sample_non_edges(keys, n, kk, rng))
    if not has_val:
        parts = dict(train=train, test_pos=test, test_neg=sampler(k))
    else:
        neg = sampler(2 * k)
        parts = dict(train=train, val_pos=val, val_neg=neg[:k], test_pos=test, test_neg=neg[k:])
    if full is not None:
        A = train_graph(parts["train"], n)
        for name in [p for p in ("val", "test") if f"{p}_pos" in parts]:
            hard, fb = hard_negatives(A, full, parts[f"{name}_pos"], seed + (1 if name == "val" else 0))
            parts[f"{name}_hard"] = hard
            parts[f"{name}_hard_fallback"] = np.array([fb])
    return parts


def split_path(name, protocol, seed):
    return C.SPLITS / f"{name}_{protocol}_seed{seed}.npz"


def make_all(networks=None, seeds=None, protocols=None, verbose=True):
    import time
    C.ensure_dirs()
    for d in networks or C.NETWORKS:
        full = load_graph(d.name)
        edges, n = edge_list(full), full.shape[0]
        t = time.time()
        for protocol in protocols or C.PROTOCOLS:
            for seed in seeds or C.SEEDS:
                parts = split(edges, n, protocol, seed, full)
                np.savez_compressed(split_path(d.name, protocol, seed),
                                    **{k: (v if v.dtype == np.float64 else v.astype(np.int32)) for k, v in parts.items()})
        if verbose:
            print(f"{d.code:4} xong sau {time.time() - t:.1f} giây", flush=True)


def check_leak(networks=None, seeds=None, protocols=None):
    """Train, val, test dương không giao nhau và phủ đủ mọi cạnh; âm không phải cạnh thật, không lặp."""
    for d in networks or C.NETWORKS:
        full = load_graph(d.name)
        n = full.shape[0]
        e = edge_list(full)
        e = e[:, 0] * n + e[:, 1]
        for protocol in protocols or C.PROTOCOLS:
            for seed in seeds or C.SEEDS:
                z = np.load(split_path(d.name, protocol, seed))
                key = {k: z[k][:, 0].astype(np.int64) * n + z[k][:, 1] for k in z.files if not k.endswith("fallback")}
                pos = np.concatenate([key[k] for k in key if k == "train" or k.endswith("_pos")])
                neg = np.concatenate([key[k] for k in key if k.endswith("_neg")])
                hard = np.concatenate([key[k] for k in key if k.endswith("_hard")])
                assert len(pos) == len(np.unique(pos)) == len(e) and np.isin(pos, e).all(), f"{d.code}: dương trùng/thiếu"
                assert len(neg) == len(np.unique(neg)) and not np.isin(neg, e).any(), f"{d.code}: cạnh âm sai"
                lo = np.minimum(z["test_hard"][:, 0], z["test_hard"][:, 1])
                hi = np.maximum(z["test_hard"][:, 0], z["test_hard"][:, 1])
                assert not np.isin(lo.astype(np.int64) * n + hi, e).any(), f"{d.code}: cạnh âm khó là cạnh thật"
    return True


def eligible(train_edges, n, pairs):
    """Cặp "đủ điều kiện": cả hai đầu mút có ít nhất một cạnh trong đồ thị huấn luyện.

    Đây là điều kiện mà mã chấm điểm của tác giả (calAuc.py) áp dụng ngầm cho phương pháp nhúng: nút cô lập
    không có vectơ, hàm cosin_distance trả None và cặp bị loại khỏi đánh giá.
    """
    deg = np.bincount(np.asarray(train_edges).ravel(), minlength=n)
    pairs = np.asarray(pairs)
    return (deg[pairs[:, 0]] > 0) & (deg[pairs[:, 1]] > 0)
