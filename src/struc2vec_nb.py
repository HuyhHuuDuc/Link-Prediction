"""struc2vec (Ribeiro và cộng sự, 2017) viết lại bằng numba, theo mã gốc leoribeiro/struc2vec.

Dùng cả ba tối ưu của bài báo struc2vec:
  OPT1  dãy bậc rút gọn (bậc, số lần)            OPT2  mỗi nút chỉ so với khoảng 2·log2(n) nút có bậc gần
  OPT3  chỉ tính đến tầng K
Khoảng cách giữa hai dãy bậc tính bằng FastDTW bán kính 1, viết lại theo gói `fastdtw`.
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from embeddings import njit, prange

# num_walks, length, window, epochs là mặc định của mã gốc; skip-gram dùng hierarchical softmax.
CONFIG = dict(num_walks=10, length=80, window=10, epochs=5, hs=1)
STAY = 0.3


# ---------------------------------------------------------------- 1. dãy bậc theo từng tầng BFS
@njit(nogil=True)
def _degree_lists(indptr, indices, degree, nodes, K):
    n = len(degree)
    seen = np.full(n, -1)
    queue = np.empty(n, dtype=np.int64)
    sizes = np.zeros((len(nodes), K + 1), dtype=np.int64)
    out_d = np.empty(1024, dtype=np.int64)
    out_f = np.empty(1024, dtype=np.int64)
    used = 0
    for r in range(len(nodes)):
        root = nodes[r]
        seen[root] = r
        queue[0] = root
        lo, hi = 0, 1
        for k in range(K + 1):
            if lo == hi:
                break
            ring = np.empty(hi - lo, dtype=np.int64)
            for i in range(lo, hi):
                ring[i - lo] = degree[queue[i]]
            ring.sort()
            if used + len(ring) > len(out_d):
                size = max(2 * len(out_d), used + len(ring))
                new_d = np.empty(size, dtype=np.int64)
                new_f = np.empty(size, dtype=np.int64)
                new_d[:used] = out_d[:used]
                new_f[:used] = out_f[:used]
                out_d, out_f = new_d, new_f
            start = used
            for d in ring:
                if used > start and out_d[used - 1] == d:
                    out_f[used - 1] += 1
                else:
                    out_d[used] = d
                    out_f[used] = 1
                    used += 1
            sizes[r, k] = used - start
            if k < K:
                end = hi
                for i in range(lo, hi):
                    u = queue[i]
                    for e in range(indptr[u], indptr[u + 1]):
                        v = indices[e]
                        if seen[v] != r:
                            seen[v] = r
                            queue[end] = v
                            end += 1
                lo, hi = hi, end
    return sizes, out_d[:used].copy(), out_f[:used].copy()


def degree_lists(indptr, indices, degree, nodes, K, workers):
    """ptr[i, k] : ptr[i, k] + sizes[i, k] là dãy (bậc, số lần) của nút nodes[i] ở tầng k."""
    chunks = [c for c in np.array_split(nodes, max(1, 4 * workers)) if len(c)]
    with ThreadPoolExecutor(workers) as ex:
        parts = list(ex.map(lambda c: _degree_lists(indptr, indices, degree, c, K), chunks))
    sizes = np.vstack([p[0] for p in parts])
    data = np.column_stack([np.concatenate([p[1] for p in parts]), np.concatenate([p[2] for p in parts])]).astype(float)
    ptr = np.concatenate([[0], np.cumsum(sizes.ravel())[:-1]]).reshape(sizes.shape)
    return ptr, sizes, data


# ---------------------------------------------------------------- 2. nút ứng viên theo bậc (OPT2)
@njit
def _candidates(order, group_start, group_degree, group_of, limit):
    n = len(order)
    G = len(group_degree)
    out = np.full((n, limit), -1, dtype=np.int64)
    for v in range(n):                          # v là chỉ số cục bộ 0..n-1
        g = group_of[v]
        count = 0
        before, after = g - 1, g + 1
        current = g
        while True:
            for i in range(group_start[current], group_start[current + 1]):
                u = order[i]
                if u != v:
                    out[v, count] = u
                    count += 1
                    if count == limit:
                        break
            if count == limit:
                break
            if current != g:
                if current == before:
                    before -= 1
                else:
                    after += 1
            if before < 0 and after >= G:
                break
            if before < 0:
                current = after
            elif after >= G:
                current = before
            elif abs(group_degree[before] - group_degree[g]) < abs(group_degree[after] - group_degree[g]):
                current = before
            else:
                current = after
    return out


def candidates(degree, limit=None):
    """limit=None: 2·log2(n)+1 ứng viên mỗi nút (OPT2). limit = n - 1: so mọi cặp nút, như `--OPT3 true` của tác giả."""
    n = len(degree)
    order = np.argsort(degree, kind="stable").astype(np.int64)
    values, counts = np.unique(degree, return_counts=True)
    group_start = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    group_of = np.searchsorted(values, degree).astype(np.int64)
    if limit is None:
        limit = int(2 * np.log2(n)) + 1         # mã gốc dừng khi số ứng viên > 2·log2(n)
    limit = min(limit, n - 1)
    return _candidates(order, group_start, values.astype(np.int64), group_of, limit)


# ---------------------------------------------------------------- 3. FastDTW bán kính 1
@njit
def _dtw(x, y, lo, hi, path_i, path_j):
    """DTW trong cửa sổ: hàng i chỉ xét cột lo[i]..hi[i]. Trả về (khoảng cách, độ dài đường đi)."""
    nx, ny = len(x), len(y)
    offset = np.empty(nx + 1, dtype=np.int64)
    offset[0] = 0
    for i in range(nx):
        offset[i + 1] = offset[i] + hi[i] - lo[i] + 1
    D = np.full(offset[nx], np.inf)
    back = np.zeros(offset[nx], dtype=np.int8)
    for i in range(nx):
        for j in range(lo[i], hi[i] + 1):
            a, b = x[i, 0], y[j, 0]
            c = ((max(a, b) + 0.5) / (min(a, b) + 0.5) - 1.0) * max(x[i, 1], y[j, 1])
            best = np.inf
            move = 0
            if i == 0 and j == 0:
                best = 0.0
            if i > 0 and lo[i - 1] <= j <= hi[i - 1]:
                v = D[offset[i - 1] + j - lo[i - 1]]
                if v < best:
                    best, move = v, 1
            if j > lo[i]:
                v = D[offset[i] + j - 1 - lo[i]]
                if v < best:
                    best, move = v, 2
            if i > 0 and lo[i - 1] <= j - 1 <= hi[i - 1]:
                v = D[offset[i - 1] + j - 1 - lo[i - 1]]
                if v < best:
                    best, move = v, 3
            D[offset[i] + j - lo[i]] = best + c
            back[offset[i] + j - lo[i]] = move
    i, j = nx - 1, ny - 1
    length = 0
    while True:
        path_i[length] = i
        path_j[length] = j
        length += 1
        move = back[offset[i] + j - lo[i]]
        if move == 0:
            break
        if move == 1:
            i -= 1
        elif move == 2:
            j -= 1
        else:
            i -= 1
            j -= 1
    return D[offset[nx - 1] + ny - 1 - lo[nx - 1]], length


@njit
def _halve(x):
    out = np.empty((len(x) // 2, 2))
    for i in range(len(out)):
        out[i, 0] = (x[2 * i, 0] + x[2 * i + 1, 0]) / 2
        out[i, 1] = (x[2 * i, 1] + x[2 * i + 1, 1]) / 2
    return out


@njit
def fastdtw(x, y, radius):
    min_size = radius + 2
    xs = [np.ascontiguousarray(x)]
    ys = [np.ascontiguousarray(y)]
    while len(xs[-1]) >= min_size and len(ys[-1]) >= min_size:
        xs.append(_halve(xs[-1]))
        ys.append(_halve(ys[-1]))
    path_i = np.empty(len(x) + len(y), dtype=np.int64)
    path_j = np.empty(len(x) + len(y), dtype=np.int64)
    dist, length = 0.0, 0
    for level in range(len(xs) - 1, -1, -1):
        a, b = xs[level], ys[level]
        nx, ny = len(a), len(b)
        lo = np.zeros(nx, dtype=np.int64)
        hi = np.full(nx, ny - 1)
        if level < len(xs) - 1:
            lo[:] = ny
            hi[:] = -1
            for p in range(length):             # nở đường đi mức thô thêm `radius` rồi phóng gấp đôi
                ci, cj = path_i[p], path_j[p]
                for r in range(2 * max(ci - radius, 0), min(2 * (ci + radius) + 2, nx)):
                    lo[r] = min(lo[r], max(2 * (cj - radius), 0))
                    hi[r] = max(hi[r], min(2 * (cj + radius) + 1, ny - 1))
        dist, length = _dtw(a, b, lo, hi, path_i, path_j)
    return dist


@njit(parallel=True)
def _distances(src, dst, ptr, sizes, data):
    K = sizes.shape[1]
    out = np.full((len(src), K), np.nan)
    for p in prange(len(src)):
        u, v = src[p], dst[p]
        total = 0.0
        for k in range(K):
            if sizes[u, k] == 0 or sizes[v, k] == 0:
                break
            total = total + fastdtw(data[ptr[u, k]:ptr[u, k] + sizes[u, k]], data[ptr[v, k]:ptr[v, k] + sizes[v, k]], 1)   # không dùng += để numba không coi là phép gộp
            out[p, k] = total                   # khoảng cách tầng k cộng dồn các tầng trước
    return out


# ---------------------------------------------------------------- 4. đồ thị nhiều tầng và bước đi
def layer_graph(src, dst, f, n):
    """Đồ thị một tầng: (indptr, nút kề, xác suất cộng dồn, số cạnh có trọng số trên trung bình)."""
    a = np.concatenate([src, dst])
    b = np.concatenate([dst, src])
    d = np.concatenate([f, f])
    order = np.argsort(a, kind="stable")
    a, b, d = a[order], b[order], d[order]
    count = np.bincount(a, minlength=n)
    indptr = np.concatenate([[0], np.cumsum(count)]).astype(np.int64)
    has = np.flatnonzero(count)
    smallest = np.zeros(n)
    smallest[has] = np.minimum.reduceat(d, indptr[has])
    w = np.exp(-(d - smallest[a]))              # trừ min của từng nút để không bị tràn xuống 0
    w /= np.bincount(a, weights=w, minlength=n)[a]
    above = np.bincount(a[w > w.mean()], minlength=n)
    total = np.cumsum(w)
    before = np.concatenate([[0.0], total])[indptr[:-1]]
    return indptr, b.astype(np.int64), total - before[a], above.astype(np.int64)


@njit(parallel=True)
def _walks(indptr, neighbors, cumulative, above, starts, length, seed):
    K = indptr.shape[0]
    out = np.empty((len(starts), length), dtype=np.int32)
    for w in prange(len(starts)):
        np.random.seed((seed + w) % 2147483647)
        v = starts[w]
        layer = 0
        out[w, 0] = v
        step = 1
        while step < length:
            if np.random.random() < STAY:
                lo, hi = indptr[layer, v], indptr[layer, v + 1]
                r = np.random.random() * cumulative[layer, hi - 1]
                while lo < hi - 1:
                    mid = (lo + hi) // 2
                    if cumulative[layer, mid - 1] > r:
                        hi = mid
                    else:
                        lo = mid
                v = neighbors[layer, lo]
                out[w, step] = v
                step = step + 1
            else:
                x = np.log(above[layer, v] + np.e)
                if np.random.random() > x / (x + 1):
                    if layer > 0:
                        layer = layer - 1
                elif layer + 1 < K and indptr[layer + 1, v + 1] > indptr[layer + 1, v]:
                    layer = layer + 1
    return out


def walks_from_graph(A, seed, K=2, num_walks=10, length=80, workers=1, cand_limit=None):
    """Bước đi struc2vec (chỉ số nút gốc). Nút cô lập bị bỏ, như mã gốc đọc từ danh sách cạnh."""
    A = A.tocsr()
    A.sort_indices()
    indptr, indices = A.indptr.astype(np.int64), A.indices.astype(np.int64)
    degree = np.diff(indptr)
    nodes = np.flatnonzero(degree)
    n = len(nodes)
    ptr, sizes, data = degree_lists(indptr, indices, degree, nodes, K, workers)
    cand = candidates(degree[nodes], cand_limit)
    src = np.repeat(np.arange(n), cand.shape[1])
    dst = cand.ravel()
    src, dst = src[dst >= 0], dst[dst >= 0]
    F = _distances(src, dst, ptr, sizes, data)

    layers = []
    for k in range(K + 1):
        ok = ~np.isnan(F[:, k])
        if not ok.any():
            break
        layers.append(layer_graph(src[ok], dst[ok], F[ok, k], n))
    size = max(len(g[1]) for g in layers)
    G_ptr = np.vstack([g[0] for g in layers])
    G_nb = np.zeros((len(layers), size), dtype=np.int64)
    G_cum = np.zeros((len(layers), size))
    for k, g in enumerate(layers):
        G_nb[k, :len(g[1])] = g[1]
        G_cum[k, :len(g[2])] = g[2]
    G_above = np.vstack([g[3] for g in layers])

    rng = np.random.default_rng(seed)
    starts = np.concatenate([rng.permutation(n) for _ in range(num_walks)]).astype(np.int64)
    walks = _walks(G_ptr, G_nb, G_cum, G_above, starts, length, int(seed) * 1_000_003)
    return nodes.astype(np.int32)[walks]


def struc2vec(A, seed, K=2, dim=128, workers=8, cand_limit=None):
    """Bước đi struc2vec rồi skip-gram (gensim). Mỗi bước đi đưa vào gensim là danh sách chuỗi ký tự."""
    from gensim.models import Word2Vec
    import gensim
    walks = walks_from_graph(A, seed, K, CONFIG["num_walks"], CONFIG["length"], workers, cand_limit)
    assert walks.ndim == 2 and walks.shape[1] == CONFIG["length"], f"bước đi sai dạng: {walks.shape}"
    n = A.shape[0]
    name = [str(i) for i in range(n)]
    sentences = [[name[v] for v in row] for row in walks.tolist()]
    kw = dict(window=CONFIG["window"], min_count=0, sg=1, hs=CONFIG["hs"], negative=5, seed=int(seed), workers=workers)
    if int(gensim.__version__.split(".")[0]) >= 4:
        kw.update(vector_size=dim, epochs=CONFIG["epochs"])
    else:
        kw.update(size=dim, iter=CONFIG["epochs"])
    model = Word2Vec(sentences, **kw)
    # nút cô lập không có trong bước đi nào (như mã gốc) nhận vectơ 0
    return np.vstack([model.wv[name[i]] if name[i] in model.wv else np.zeros(dim) for i in range(n)]).astype(np.float32)
