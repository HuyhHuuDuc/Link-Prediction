"""Hàm tiện ích dùng chung."""
import numpy as np
from scipy.stats import rankdata


def order_codes(values, digits=11):
    """Đổi điểm thành mã thứ tự nguyên, giữ nguyên thứ hạng kể cả khi điểm rất nhỏ (Katz).

    Làm tròn theo CHỮ SỐ CÓ NGHĨA để sai số số thực không phá các điểm bằng nhau;
    giá trị nhỏ hơn 1e-18 coi là 0.
    """
    values = np.asarray(values, dtype=float)
    v = np.where(np.abs(values) < 1e-18, 0.0, values)
    exp = np.floor(np.log10(np.abs(v), out=np.zeros_like(v), where=v != 0))
    scale = 10.0 ** (digits - exp)
    rounded = np.where(v != 0, np.round(v * scale) / scale, 0.0)
    return np.unique(rounded, return_inverse=True)[1].astype(float)


def fast_auc(y, score):
    """AUC (điểm bằng nhau tính 0,5) theo hạng; nan nếu thiếu một lớp."""
    y = np.asarray(y)
    pos = int((y == 1).sum())
    neg = len(y) - pos
    if pos == 0 or neg == 0:
        return float("nan")
    r = rankdata(score)
    return float((r[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def auc(y, score):
    """AUC sau khi đổi điểm thành mã thứ tự (ổn định với điểm rất nhỏ)."""
    return fast_auc(y, order_codes(score))


def pairs_from_columns(columns, pairs, n):
    """Chấm điểm các cặp khi phương pháp chỉ tính được theo cột (Katz, ACT)."""
    pairs = np.asarray(pairs)
    sources, inverse = np.unique(pairs[:, 0], return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    starts = np.searchsorted(inverse[order], np.arange(len(sources) + 1))
    batch = max(1, int(4_000_000 // n))
    out = np.empty(len(pairs))
    for s in range(0, len(sources), batch):
        S = columns(sources[s:s + batch])
        for j in range(S.shape[1]):
            idx = order[starts[s + j]:starts[s + j + 1]]
            out[idx] = S[pairs[idx, 1], j]
    return out
