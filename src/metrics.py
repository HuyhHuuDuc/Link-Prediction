"""Chỉ số từ điểm của từng cặp: AUC (mọi cặp), AUC đủ điều kiện, AUC với cạnh âm khó."""
import numpy as np

from splits import eligible
from utils import auc


def pair_layout(split, part="test"):
    """(các cặp, nhãn, số dương, số âm, số âm khó) theo thứ tự [dương, âm đều, âm khó]."""
    pos, neg = split[f"{part}_pos"], split[f"{part}_neg"]
    hard = split[f"{part}_hard"]
    pairs = np.vstack([pos, neg, hard]).astype(np.int64)
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg)), np.zeros(len(hard))]
    return pairs, y, len(pos), len(neg), len(hard)


def evaluate_scores(scores, n_pos, n_neg, n_hard, elig):
    """AUC trên mọi cặp và trên cặp đủ điều kiện; AUC với âm khó. `elig` cùng thứ tự [dương, âm, khó]."""
    scores = np.asarray(scores, dtype=float)
    p = slice(0, n_pos)
    q = slice(n_pos, n_pos + n_neg)
    h = slice(n_pos + n_neg, n_pos + n_neg + n_hard)
    y = np.r_[np.ones(n_pos), np.zeros(n_neg)]
    out = dict(AUC=auc(y, np.r_[scores[p], scores[q]]))
    ep, eq, eh = elig[p], elig[q], elig[h]
    out["n_pos_dudieukien"] = int(ep.sum())
    out["n_neg_dudieukien"] = int(eq.sum())
    ok = ep.sum() >= 2 and eq.sum() >= 2
    out["AUC_dudieukien"] = auc(np.r_[np.ones(ep.sum()), np.zeros(eq.sum())],
                                np.r_[scores[p][ep], scores[q][eq]]) if ok else float("nan")
    yh = np.r_[np.ones(n_pos), np.zeros(n_hard)]
    out["AUC_kho"] = auc(yh, np.r_[scores[p], scores[h]])
    okh = ep.sum() >= 2 and eh.sum() >= 2
    out["AUC_kho_dudieukien"] = auc(np.r_[np.ones(ep.sum()), np.zeros(eh.sum())],
                                    np.r_[scores[p][ep], scores[h][eh]]) if okh else float("nan")
    return out


def eligibility_mask(split, part="test"):
    pairs, _, n_pos, n_neg, n_hard = pair_layout(split, part)
    n = int(max(split["train"].max(), pairs.max())) + 1
    return eligible(split["train"], n, pairs)


# ----------------------------------------------------------------------------- độ đo bổ sung (AP, Precision@K)
# Tính lại được từ điểm đã lưu trong scores/ (thứ tự [dương, âm, âm khó]) nên không cần chạy lại phương pháp.
# Không gộp vào evaluate_scores để không đổi cột của các tệp results/raw/*.csv đã có.
PREC_KS = (100,)          # Precision@K với K cố định; thêm "P_at_R" với K = số cạnh dương (R-precision)


def average_precision(y, score):
    """Average Precision (diện tích dưới đường precision-recall, cách tính của scikit-learn).
    Điểm bằng nhau được xét cùng một ngưỡng nên không phụ thuộc thứ tự ngẫu nhiên."""
    from sklearn.metrics import average_precision_score
    y = np.asarray(y)
    if y.min() == y.max():
        return float("nan")
    return float(average_precision_score(y, np.asarray(score, dtype=float)))


def precision_at_k(y, score, k):
    """Tỉ lệ cạnh thật trong K cặp điểm cao nhất. Nhóm điểm bằng nhau ở ranh giới K được tính theo kỳ vọng
    (như phá hoà ngẫu nhiên), để CN, PA... có nhiều điểm trùng không bị lợi hay thiệt do thứ tự lưu."""
    y = np.asarray(y, dtype=float)
    s = np.asarray(score, dtype=float)
    k = int(min(k, len(s)))
    if k <= 0:
        return float("nan")
    order = np.argsort(-s, kind="stable")
    thr = s[order[k - 1]]
    above = s > thr
    tied = s == thr
    need = k - int(above.sum())
    return float((y[above].sum() + need * y[tied].mean()) / k)


def extra_metrics(scores, n_pos, n_neg, n_hard, ks=PREC_KS):
    """AP, Precision@K (K trong ks), R-precision trên [dương, âm]; AP với cạnh âm khó."""
    scores = np.asarray(scores, dtype=float)
    sp_, sn = scores[:n_pos], scores[n_pos:n_pos + n_neg]
    sh = scores[n_pos + n_neg:n_pos + n_neg + n_hard]
    y = np.r_[np.ones(n_pos), np.zeros(n_neg)]
    s = np.r_[sp_, sn]
    out = dict(AP=average_precision(y, s))
    for k in ks:
        out[f"P_at_{k}"] = precision_at_k(y, s, k)
    out["P_at_R"] = precision_at_k(y, s, n_pos)
    if n_hard:
        out["AP_kho"] = average_precision(np.r_[np.ones(n_pos), np.zeros(n_hard)], np.r_[sp_, sh])
    return out
