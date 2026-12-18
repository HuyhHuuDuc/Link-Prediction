"""Trích đồ thị con bao quanh 1 bước của một cặp nút và gán nhãn DRNL (theo SEAL). Chỉ dùng numpy."""
import numpy as np

MAX_Z = 100


def _bfs(M, start, removed):
    m = len(M)
    dist = np.full(m, -1)
    dist[start] = 0
    seen = np.zeros(m, dtype=bool)
    seen[start] = seen[removed] = True
    front = [start]
    d = 0
    while len(front):
        d += 1
        reach = M[front].any(0) & ~seen
        seen |= reach
        front = np.flatnonzero(reach)
        dist[front] = d
    return dist


def drnl(M):
    """Nhãn DRNL; nút 0 và 1 là hai đầu cạnh đích. Nút không tới được một trong hai đầu nhận nhãn 0."""
    a = _bfs(M, 0, 1)
    b = _bfs(M, 1, 0)
    d = a + b
    z = 1 + np.minimum(a, b) + (d // 2) * (d // 2 + d % 2 - 1)
    z[(a < 0) | (b < 0)] = 0
    z[:2] = 1
    return np.minimum(z, MAX_Z - 1)


class Extractor:
    def __init__(self, A, max_neighbors=50, seed=0):
        A = A.tocsr()
        self.indptr, self.indices = A.indptr, A.indices
        self.position = np.full(A.shape[0], -1)
        self.max_neighbors = max_neighbors
        self.rng = np.random.default_rng(seed)

    def _neighbors(self, u, other):
        nb = self.indices[self.indptr[u]:self.indptr[u + 1]]
        nb = nb[nb != other]
        if len(nb) > self.max_neighbors:
            nb = self.rng.choice(nb, self.max_neighbors, replace=False)
        return nb

    def __call__(self, u, v):
        """Trả về (nút gốc, cạnh 2 x e theo chỉ số cục bộ, nhãn). Cạnh đích (u, v) bị bỏ."""
        rest = np.union1d(self._neighbors(u, v), self._neighbors(v, u))
        nodes = np.concatenate([[u, v], rest[(rest != u) & (rest != v)]]).astype(np.int64)
        m = len(nodes)
        self.position[nodes] = np.arange(m)
        starts, ends = self.indptr[nodes], self.indptr[nodes + 1]
        count = ends - starts
        offset = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
        src = np.repeat(np.arange(m), count)
        dst = self.position[self.indices[np.repeat(starts, count) + offset]]
        self.position[nodes] = -1
        keep = (dst >= 0) & ~((src < 2) & (dst < 2))
        src, dst = src[keep], dst[keep]
        M = np.zeros((m, m), dtype=bool)
        M[src, dst] = True
        return nodes, np.vstack([src, dst]), drnl(M)
