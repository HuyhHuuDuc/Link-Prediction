"""Chọn siêu tham số CHỈ bằng dữ liệu huấn luyện/xác thực (không bao giờ dùng tập kiểm tra)."""
import numpy as np

import config as C
from data import train_graph
from mf import MF
from splits import sample_non_edges, sample_non_edges_dc
from utils import fast_auc


def validation_pairs(ctx, seed_shift=555):
    """(đồ thị học, cặp xác thực, nhãn). improve: dùng val có sẵn. repro: tách 10 % cạnh huấn luyện làm xác thực
    (đồ thị học bỏ các cạnh này), âm lấy đều trong cặp không phải cạnh huấn luyện."""
    if "val_pos" in ctx.split:
        pairs, y = ctx.val
        return ctx.A, pairs, y
    train = ctx.split["train"].astype(np.int64)
    rng = np.random.default_rng(ctx.seed + seed_shift)
    perm = rng.permutation(len(train))
    k = max(1, int(round(C.TEST_FRAC * len(train))))
    val_pos, rest = train[perm[:k]], train[perm[k:]]
    keys = train[:, 0] * ctx.n + train[:, 1]
    if C.is_dc(ctx.protocol):
        val_neg = sample_non_edges_dc(keys, ctx.n, k, rng, np.bincount(rest.ravel(), minlength=ctx.n))
    else:
        val_neg = sample_non_edges(keys, ctx.n, k, rng)
    pairs = np.vstack([val_pos, val_neg])
    return train_graph(rest, ctx.n), pairs, np.r_[np.ones(k), np.zeros(k)]


def fit_mf(ctx, k=5):
    """Chọn (reg, số epoch) tốt nhất theo AUC xác thực, rồi học lại trên toàn bộ đồ thị huấn luyện."""
    Av, pairs, y = validation_pairs(ctx)
    best = (-1.0, None, None)
    for reg in C.MF_REGS:
        trace = {}

        def on_epoch(epoch, model):
            trace[epoch] = fast_auc(y, model.score_pairs(pairs))

        MF(Av, ctx.seed, k=k, reg=reg, epochs=C.MF_MAX_EPOCHS, lr=C.MF_LR, on_epoch=on_epoch)
        epoch = max(trace, key=trace.get)
        if trace[epoch] > best[0]:
            best = (trace[epoch], reg, epoch)
    m = MF(ctx.A, ctx.seed, k=k, reg=best[1], epochs=best[2], lr=C.MF_LR)
    m.chosen = dict(val_auc=best[0], reg=best[1], epochs=best[2])
    return m
