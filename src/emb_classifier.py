"""Nhúng nút + bộ phân loại liên kết (theo gợi ý của đề tài: "Node2Vec kết hợp bộ phân loại liên kết").

Đặc trưng của cặp (u, v) là tích Hadamard z_u ⊙ z_v của hai vectơ nhúng đã chuẩn hoá (Grover & Leskovec 2016),
bộ phân loại là hồi quy logistic. Nhúng học trên ĐỒ THỊ HUẤN LUYỆN (dùng lại tệp đệm embeddings/ của notebook 04/15),
bộ phân loại chỉ học trên cặp XÁC THỰC của chính giao thức (cạnh âm cùng kiểu với tập kiểm tra, như HSE-LP);
tham số điều chuẩn C chọn bằng kiểm định chéo 5 phần trên cặp xác thực. Không bước nào dùng cạnh kiểm tra.
Chỉ chạy được ở giao thức có tập xác thực (improve*).
"""
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config as C

CS = (0.01, 0.1, 1.0, 10.0)
warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")   # đổi tên tham số C ở bản mới


def unit_rows(X, degree):
    """Chuẩn hoá L2 từng hàng; nút bậc 0 trong đồ thị huấn luyện nhận vectơ 0 (như embeddings.Cosine)."""
    X = np.asarray(X, dtype=np.float64).copy()
    X[np.asarray(degree) == 0] = 0.0
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


class EmbeddingLR:
    def __init__(self, X, degree, val_pos, val_neg, seed):
        self.X = unit_rows(X, degree).astype(np.float32)
        pairs = np.vstack([val_pos, val_neg]).astype(np.int64)
        y = np.r_[np.ones(len(val_pos)), np.zeros(len(val_neg))]
        F = self.features(pairs)
        folds = StratifiedKFold(5, shuffle=True, random_state=seed)
        cv = {c: cross_val_score(self._model(c), F, y, cv=folds, scoring="roc_auc").mean() for c in CS}
        self.C = max(cv, key=cv.get)            # lưới nhỏ, viết tay để chạy giống nhau trên mọi phiên bản scikit-learn
        self.val_auc_cv = float(cv[self.C])
        self.model = self._model(self.C).fit(F, y)
        self.extra_mb = self.X.nbytes / 1024 ** 2

    @staticmethod
    def _model(c):
        return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000))

    def features(self, pairs):
        pairs = np.asarray(pairs, dtype=np.int64)
        return self.X[pairs[:, 0]] * self.X[pairs[:, 1]]

    def score_pairs(self, pairs):
        return self.model.predict_proba(self.features(pairs))[:, 1]


def builder(name="Node2vec"):
    """Hàm dựng cho runner.run. Cần tệp nhúng đã lưu; nếu thiếu thì emb_methods.compute tự học lại (cần numba, gensim)."""
    def build(ctx):
        if not C.PROTOCOL_SPEC[ctx.protocol][0]:
            raise ValueError(f"{ctx.protocol} không có tập xác thực để huấn luyện bộ phân loại")
        import emb_methods
        X = emb_methods.compute(ctx, name)
        return EmbeddingLR(X, np.diff(ctx.A.indptr), ctx.split["val_pos"], ctx.split["val_neg"], ctx.seed)
    return build
