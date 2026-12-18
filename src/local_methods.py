"""Độ đo láng giềng cục bộ: CN, Salton, Jaccard, AA, RA, PA, cùng bộ đặc trưng cho HSE-LP."""
import numpy as np

NAMES = ["CN", "Salton", "Jaccard", "AA", "RA", "PA"]
FEATURES = ["CN", "JI", "AA", "RA", "PA", "LP3"]     # LP3: số đường đi độ dài 3


def weights(d):
    aa = np.zeros_like(d, dtype=float)
    ra = np.zeros_like(d, dtype=float)
    aa[d > 1] = 1.0 / np.log(d[d > 1])
    ra[d > 0] = 1.0 / d[d > 0]
    return aa, ra


class Heuristic:
    """Một độ đo cục bộ; score_pairs(pairs) -> điểm."""
    extra_mb = 0.0

    def __init__(self, A, name):
        assert name in NAMES
        self.A, self.name = A.tocsr(), name
        self.d = np.diff(self.A.indptr).astype(float)
        self.w_aa, self.w_ra = weights(self.d)

    def score_pairs(self, pairs, batch=20000):
        A, d, method = self.A, self.d, self.name
        pairs = np.asarray(pairs)
        out = np.empty(len(pairs))
        for s in range(0, len(pairs), batch):
            u, v = pairs[s:s + batch, 0], pairs[s:s + batch, 1]
            if method == "PA":
                out[s:s + batch] = d[u] * d[v]
                continue
            M = A[u].multiply(A[v]).tocsr()
            if method == "AA":
                out[s:s + batch] = M @ self.w_aa
                continue
            if method == "RA":
                out[s:s + batch] = M @ self.w_ra
                continue
            cn = np.asarray(M.sum(axis=1)).ravel()
            if method == "CN":
                out[s:s + batch] = cn
            else:
                den = np.sqrt(d[u] * d[v]) if method == "Salton" else d[u] + d[v] - cn
                out[s:s + batch] = np.divide(cn, den, out=np.zeros_like(cn), where=den > 0)
        return out


class LocalFeatures:
    """Ma trận đặc trưng (số cặp x 6): CN, JI, AA, RA, PA, LP3 (đều chưa lấy log)."""

    def __init__(self, A):
        self.A = A.tocsr()
        self.d = np.diff(self.A.indptr).astype(float)
        self.w_aa, self.w_ra = weights(self.d)

    def pairs(self, pairs, lp3=True, batch=4000):
        A, d = self.A, self.d
        pairs = np.asarray(pairs)
        out = np.zeros((len(pairs), 6))
        for s in range(0, len(pairs), batch):
            u, v = pairs[s:s + batch, 0], pairs[s:s + batch, 1]
            Au, Av = A[u], A[v]
            M = Au.multiply(Av).tocsr()
            cn = np.asarray(M.sum(axis=1)).ravel()
            union = d[u] + d[v] - cn
            out[s:s + batch, 0] = cn
            out[s:s + batch, 1] = np.divide(cn, union, out=np.zeros_like(cn), where=union > 0)
            out[s:s + batch, 2] = M @ self.w_aa
            out[s:s + batch, 3] = M @ self.w_ra
            out[s:s + batch, 4] = d[u] * d[v]
            if lp3:
                out[s:s + batch, 5] = np.asarray((Au @ A).multiply(Av).sum(axis=1)).ravel()
        return out
