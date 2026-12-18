"""Đường cơ sở "null" chỉ dùng bậc nút (không nhìn cấu trúc nào khác).

Mục đích (RQ1): nếu một phương pháp chỉ hơn các đường này một chút thì phần lớn AUC của nó đến từ lệch bậc,
không phải từ việc nắm được cấu trúc liên kết.
  Null_tong_bac : d(u) + d(v)
  Null_min_bac  : min(d(u), d(v))
(PA = d(u)·d(v) đã có ở local_methods; ba đường này đều chỉ phụ thuộc bậc HUẤN LUYỆN.)
"""
import numpy as np


class DegreeNull:
    extra_mb = 0.0

    def __init__(self, A, kind="sum"):
        assert kind in ("sum", "min")
        self.kind = kind
        self.d = np.diff(A.tocsr().indptr).astype(float)

    def score_pairs(self, pairs):
        pairs = np.asarray(pairs)
        a, b = self.d[pairs[:, 0]], self.d[pairs[:, 1]]
        return a + b if self.kind == "sum" else np.minimum(a, b)


NAMES = {"Null_tong_bac": "sum", "Null_min_bac": "min"}
