"""HSE-LP: kết hợp điểm cục bộ và điểm nhúng.

HSELPv1 : tổ hợp tuyến tính. s = λ·(cos+1)/2 + (1−λ)·Σ w_k·log1p(f_k)/ref_k; chọn λ, w, bộ nhúng theo AUC trên val.
HSELPv2 : bản cải tiến. Thay tổ hợp tuyến tính bằng bộ học phi tuyến (GradientBoosting) xếp chồng trên các đặc trưng
          log1p(CN, JI, AA, RA, PA, LP3) và cosine của VERSE/Node2vec. Chỉ huấn luyện trên cặp xác thực
          (không dùng tập kiểm tra). Tuỳ chọn thêm cạnh âm "khó" (hai bước) vào tập huấn luyện bộ học.
"""
from itertools import product

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

import config as C
import embeddings
from local_methods import FEATURES, LocalFeatures
from splits import split_path
from utils import fast_auc

LOCAL5 = FEATURES[:5]
LAMBDAS = np.round(np.arange(0, 1.01, 0.1), 1)


def weight_grid(step=4, size=5):
    return np.array([c for c in product(range(step + 1), repeat=size) if sum(c) == step], float) / step


def get_embeddings(ctx, names):
    """Nhúng học trên ĐỒ THỊ HUẤN LUYỆN của ctx (nạp từ embeddings/ nếu đã lưu, nếu không thì tính ngay)."""
    import emb_methods
    return {name: emb_methods.compute(ctx, name) for name in names}


class HSELPv1:
    """Tổ hợp tuyến tính. mode: "full" | "local" (λ=0) | "embedding" (λ=1)."""

    def __init__(self, A, vectors, val_pos, val_neg, seed, mode="full", max_select=20_000):
        deg = np.diff(A.indptr)
        self.local = LocalFeatures(A)
        self.cosines = {k: embeddings.Cosine(X, degree=deg) for k, X in vectors.items()}
        pairs = np.vstack([val_pos, val_neg])
        y = np.r_[np.ones(len(val_pos)), np.zeros(len(val_neg))]
        L = np.log1p(self.local.pairs(pairs, lp3=False)[:, :5])
        ref = np.percentile(L, 99, axis=0)
        self.ref = np.where(ref > 0, ref, np.maximum(L.max(0), 1.0))
        L = L / self.ref
        if len(y) > max_select:
            idx = np.random.default_rng(seed).choice(len(y), max_select, replace=False)
            pairs, y, L = pairs[idx], y[idx], L[idx]
        weights = weight_grid()
        local = L @ weights.T
        emb = {k: (c.score_pairs(pairs) + 1) / 2 for k, c in self.cosines.items()}
        best = (-1.0, None, 0.0, None)
        lambdas = {"full": LAMBDAS, "local": [0.0], "embedding": [1.0]}[mode]
        for lam in lambdas:
            for name in (emb if lam > 0 else [None]):
                for w in range(len(weights) if lam < 1 else 1):
                    s = (1 - lam) * local[:, w] if lam < 1 else 0.0
                    if lam > 0:
                        s = s + lam * emb[name]
                    a = fast_auc(y, s)
                    if a > best[0] + 1e-12:
                        best = (a, name, float(lam), weights[w])
        self.val_auc, self.name, self.lam, self.weights = best
        self.extra_mb = self.cosines[self.name].extra_mb if self.name else 0.0

    def params(self):
        out = dict(nhung=self.name or "-", lam=self.lam, val_auc=self.val_auc)
        out.update({f"w_{m}": (w if self.lam < 1 else 0.0) for m, w in zip(LOCAL5, self.weights)})
        return out

    def score_pairs(self, pairs):
        pairs = np.asarray(pairs)
        s = 0.0
        if self.lam < 1:
            raw = self.local.pairs(pairs, lp3=False)
            for k in range(5):
                if self.weights[k] > 0:
                    s = s + (1 - self.lam) * self.weights[k] * np.log1p(raw[:, k]) / self.ref[k]
        if self.lam > 0:
            s = s + self.lam * (self.cosines[self.name].score_pairs(pairs) + 1) / 2
        return s


class HSELPv2:
    """Bộ xếp chồng học trên cặp xác thực.

    use   : tập con của ("local", "lp3", "embed")
    model : "gb" (HistGradientBoosting, mặc định) | "lr" (hồi quy logistic, để so sánh)
    hard  : nếu True, thêm cạnh âm khó (val_hard) vào tập huấn luyện bộ học với trọng số `hard_weight`
    """

    def __init__(self, A, vectors, split, seed, use=("local", "lp3", "embed"), model="gb", hard=False,
                 hard_weight=1.0):
        deg = np.diff(A.indptr)
        self.use = tuple(use)
        self.feat = LocalFeatures(A)
        self.cosines = {k: embeddings.Cosine(X, degree=deg) for k, X in vectors.items()} if "embed" in use else {}
        pos, neg = split["val_pos"], split["val_neg"]
        pairs = [pos, neg]
        y = [np.ones(len(pos)), np.zeros(len(neg))]
        w = [np.ones(len(pos)), np.ones(len(neg))]
        if hard:
            h = split["val_hard"]
            pairs.append(h)
            y.append(np.zeros(len(h)))
            w.append(np.full(len(h), hard_weight))
            w[0] = w[0] * (1 + hard_weight) / 2         # giữ cân bằng trọng số lớp dương và âm
        pairs, y, w = np.vstack(pairs), np.concatenate(y), np.concatenate(w)
        X = self._features(pairs)
        if model == "gb":
            self.clf = HistGradientBoostingClassifier(max_depth=3, max_iter=150, learning_rate=0.08, random_state=seed)
        else:
            self.clf = LogisticRegression(C=1.0, max_iter=2000)
        self.clf.fit(X, y, sample_weight=w)
        self.extra_mb = sum(c.extra_mb for c in self.cosines.values())

    def _features(self, pairs):
        pairs = np.asarray(pairs)
        cols = []
        if "local" in self.use or "lp3" in self.use:
            F = np.log1p(self.feat.pairs(pairs, lp3="lp3" in self.use))
            keep = [i for i, name in enumerate(FEATURES) if (name == "LP3" and "lp3" in self.use) or
                    (name != "LP3" and "local" in self.use)]
            cols.append(F[:, keep])
        for c in self.cosines.values():
            cols.append(c.score_pairs(pairs)[:, None])
        return np.hstack(cols)

    def score_pairs(self, pairs):
        return self.clf.predict_proba(self._features(pairs))[:, 1]


def uniform_val_split(ctx):
    """Bản sao của ctx.split mà cạnh âm xác thực là cạnh âm ĐỀU của giao thức gốc (bỏ hậu tố _dc).

    Giao thức `X_dc` dùng chung train và val_pos với `X` (đã kiểm tra), chỉ khác cạnh âm. Nhờ vậy có thể huấn luyện bộ học HSE
    trên cạnh âm đều rồi chấm trên cạnh âm hiệu chỉnh bậc, để tách "học đúng phân phối cạnh âm" khỏi "có đặc trưng tốt"."""
    base = np.load(split_path(ctx.net.name, C.train_family(ctx.protocol), ctx.seed))
    z = dict(ctx.split)
    for k in ("val_neg", "val_hard"):
        z[k] = base[k]
    return z


def method_list(params=None, unif=False):
    """Danh sách (tên, hàm dựng) của HSE-LP, dùng cho notebook 10.

    params: danh sách để ghi tham số đã chọn của HSE-v1 (nếu muốn lưu).
    unif  : thêm HSE-v1-unif và HSE-v2-unif (bộ học xem cạnh âm xác thực là cạnh âm đều dù chấm trên giao thức khác)."""
    def pick(ctx, uniform):
        return uniform_val_split(ctx) if uniform else ctx.split

    def v1(mode, uniform=False):
        def build(ctx):
            z = pick(ctx, uniform)
            m = HSELPv1(ctx.A, get_embeddings(ctx, ["VERSE", "Node2vec"]), z["val_pos"], z["val_neg"], ctx.seed, mode=mode)
            if params is not None:
                params.append(dict(ky_hieu=ctx.net.code, giao_thuc=ctx.protocol, seed=ctx.seed,
                                   che_do=mode + ("-unif" if uniform else ""), **m.params()))
            return m
        return build

    def v2(uniform=False, **kw):
        def build(ctx):
            return HSELPv2(ctx.A, get_embeddings(ctx, ["VERSE", "Node2vec"]), pick(ctx, uniform), ctx.seed, **kw)
        return build

    methods = [("HSE-v1", v1("full")), ("HSE-v1-cuc-bo", v1("local")), ("HSE-v1-nhung", v1("embedding")),
               ("HSE-v2-cuc-bo", v2(use=("local",))), ("HSE-v2-lp3", v2(use=("local", "lp3"))),
               ("HSE-v2-LR", v2(model="lr")), ("HSE-v2", v2()), ("HSE-v2-hard", v2(hard=True))]
    if unif:
        methods += [("HSE-v1-unif", v1("full", uniform=True)), ("HSE-v2-unif", v2(uniform=True))]
    return methods
