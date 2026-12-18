"""Phân rã ma trận cho dự đoán liên kết: s(u,v) = b0 + b_u + b_v + <p_u, p_v>.

Cùng dạng mô hình mà MF.m đưa vào libFM (đặc trưng là hai nút, k nhân tố, cạnh âm bằng số cạnh dương),
nhưng tối ưu bằng Adam trên hàm mất mát logistic thay cho MCMC của libFM.
"""
import numpy as np


class MF:
    extra_mb = 0.0

    def __init__(self, A, seed, k=5, reg=0.01, epochs=50, lr=0.05, on_epoch=None):
        n = A.shape[0]
        rng = np.random.default_rng(seed)
        coo = A.tocoo()
        up = coo.row < coo.col
        pos = np.column_stack([coo.row[up], coo.col[up]]).astype(np.int64)
        keys = pos[:, 0] * n + pos[:, 1]
        neg = np.empty((0, 2), dtype=np.int64)
        while len(neg) < len(pos):                      # cạnh âm: cặp không kề trong đồ thị huấn luyện
            c = rng.integers(0, n, size=(len(pos), 2))
            c.sort(axis=1)
            c = c[(c[:, 0] != c[:, 1]) & ~np.isin(c[:, 0] * n + c[:, 1], keys)]
            neg = np.vstack([neg, c])
        pairs = np.vstack([pos, neg[:len(pos)]])
        y = np.r_[np.ones(len(pos)), np.zeros(len(pos))]
        count = np.bincount(pairs.ravel(), minlength=n).astype(float)

        self.b0 = 0.0
        # cột 0: hệ số chệch của nút; cột 1..k: nhân tố tiềm ẩn
        self.W = np.zeros((n, k + 1))
        self.W[:, 1:] = rng.normal(0, 0.1, size=(n, k))
        m, v = np.zeros_like(self.W), np.zeros_like(self.W)
        batch = max(2048, len(pairs) // 100)
        step = 0
        for epoch in range(1, epochs + 1):
            order = rng.permutation(len(pairs))
            for s in range(0, len(order), batch):
                idx = order[s:s + batch]
                u, w = pairs[idx, 0], pairs[idx, 1]
                Wu, Ww = self.W[u], self.W[w]
                z = self.b0 + Wu[:, 0] + Ww[:, 0] + np.einsum("ij,ij->i", Wu[:, 1:], Ww[:, 1:])
                err = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30))) - y[idx]
                gu, gw = Ww * err[:, None], Wu * err[:, None]
                gu[:, 0] = err
                gw[:, 0] = err
                gu += reg * Wu / count[u][:, None]       # phạt L2 chia đều cho số mẫu chứa nút
                gw += reg * Ww / count[w][:, None]
                nodes, inv = np.unique(np.r_[u, w], return_inverse=True)
                G = np.column_stack([np.bincount(inv, weights=np.r_[gu[:, j], gw[:, j]], minlength=len(nodes))
                                     for j in range(k + 1)])
                step += 1
                # Adam "lười": chỉ cập nhật các nút có trong lô
                m[nodes] = 0.9 * m[nodes] + 0.1 * G
                v[nodes] = 0.99 * v[nodes] + 0.01 * G * G
                self.W[nodes] -= lr * m[nodes] / (np.sqrt(v[nodes]) + 1e-8)
                self.b0 -= 0.1 * err.mean()
            if on_epoch:
                on_epoch(epoch, self)

    def score_pairs(self, pairs):
        Wu, Ww = self.W[pairs[:, 0]], self.W[pairs[:, 1]]
        return self.b0 + Wu[:, 0] + Ww[:, 0] + np.einsum("ij,ij->i", Wu[:, 1:], Ww[:, 1:])

    def columns(self, sources):
        S = self.W[sources]
        return self.b0 + self.W[:, :1] + S[:, 0][None, :] + self.W[:, 1:] @ S[:, 1:].T
