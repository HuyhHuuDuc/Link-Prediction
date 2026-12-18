"""LPI, Katz, ACT bằng ma trận thưa (tương đương LocalPath.m, Katz.m, ACT.m của tác giả)."""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh, splu

from utils import pairs_from_columns


def _one_hot(nodes, n):
    E = np.zeros((n, len(nodes)))
    E[nodes, np.arange(len(nodes))] = 1.0
    return E


def _lu(M):
    lu = splu(M.tocsc(), permc_spec="MMD_AT_PLUS_A", options=dict(SymmetricMode=True))
    return lu, (lu.L.nnz + lu.U.nnz) * 12 / 1024 ** 2


def lambda_max(A):
    """Trị riêng lớn nhất của ma trận kề (để kiểm tra điều kiện hội tụ beta * lambda_max < 1 của Katz)."""
    return float(eigsh(A.astype(float), k=1, which="LA", return_eigenvectors=False)[0])


class LPI:
    """S = A^2 + eps * A^3."""
    extra_mb = 0.0

    def __init__(self, A, eps=0.001):
        self.A, self.eps = A, eps
        self.deg = np.diff(A.indptr)

    def score_pairs(self, pairs, batch=2000):
        pairs = np.asarray(pairs)
        u, v = pairs[:, 0].copy(), pairs[:, 1].copy()
        swap = self.deg[u] > self.deg[v]          # S đối xứng: khai triển từ đầu mút bậc thấp
        u[swap], v[swap] = v[swap], u[swap]
        out = np.empty(len(pairs))
        for s in range(0, len(pairs), batch):
            Au, Av = self.A[u[s:s + batch]], self.A[v[s:s + batch]]
            two = np.asarray(Au.multiply(Av).sum(axis=1)).ravel()
            three = np.asarray((Au @ self.A).multiply(Av).sum(axis=1)).ravel()
            out[s:s + batch] = two + self.eps * three
        return out


class Katz:
    """S = (I - beta*A)^-1 - I, nghịch đảo trực tiếp như mã gốc.

    Khi beta >= 1 / trị riêng lớn nhất của A, chuỗi Katz không hội tụ và S có thể âm;
    mã gốc vẫn dùng kết quả nghịch đảo nên ở đây giữ nguyên (notebook 03 ghi lại điều kiện hội tụ).
    """
    def __init__(self, A, beta):
        n = A.shape[0]
        self.n = n
        self.lu, self.extra_mb = _lu(sp.identity(n, format="csc") - beta * A)

    def columns(self, sources):
        E = _one_hot(sources, self.n)
        return self.lu.solve(E) - E

    def score_pairs(self, pairs):
        return pairs_from_columns(self.columns, np.asarray(pairs), self.n)


class ACT:
    """s(x, y) = 1 / (1 + L+xx + L+yy - 2 L+xy), L+ là giả nghịch đảo của ma trận Laplace.

    L+ e_x được giải chính xác bằng Laplace "nối đất" (bỏ một nút mỗi thành phần liên thông)
    rồi trừ trung bình theo thành phần, không cần ma trận dày n x n.
    """
    def __init__(self, A):
        n = A.shape[0]
        self.n = n
        d = np.asarray(A.sum(axis=1)).ravel()
        L = (sp.diags(d) - A).tocsr()
        _, self.comp = connected_components(A, directed=False)
        self.size = np.bincount(self.comp)
        ground = np.unique(self.comp, return_index=True)[1]
        self.keep = np.setdiff1d(np.arange(n), ground)
        self.lu, self.extra_mb = _lu(L[self.keep][:, self.keep])
        self.diag = np.full(n, np.nan)

    def _pinv_columns(self, nodes):
        c = self.comp
        B = _one_hot(nodes, self.n)
        B -= (c[:, None] == c[nodes][None, :]) / self.size[c][:, None]
        Z = np.zeros_like(B)
        Z[self.keep] = self.lu.solve(B[self.keep])
        sums = np.zeros((len(self.size), len(nodes)))
        np.add.at(sums, c, Z)
        P = Z - (sums / self.size[:, None])[c]
        self.diag[nodes] = P[nodes, np.arange(len(nodes))]
        return P

    def _need_diag(self, nodes):
        todo = np.unique(nodes)
        todo = todo[np.isnan(self.diag[todo])]
        batch = max(1, int(4_000_000 // self.n))
        for s in range(0, len(todo), batch):
            self._pinv_columns(todo[s:s + batch])

    def score_pairs(self, pairs):
        pairs = np.asarray(pairs)
        self._need_diag(pairs.ravel())
        cross = pairs_from_columns(self._pinv_columns, pairs, self.n)
        return 1.0 / (1.0 + self.diag[pairs[:, 0]] + self.diag[pairs[:, 1]] - 2 * cross)
