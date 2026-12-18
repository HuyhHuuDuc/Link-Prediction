"""Biểu diễn nút: DeepWalk, Node2vec, VERSE và chấm điểm bằng cosine.

Bước đi ngẫu nhiên và VERSE viết bằng numba. Nếu không có numba thì mã vẫn chạy bằng Python thuần
(rất chậm, chỉ để kiểm thử trên đồ thị nhỏ).
"""
import numpy as np

try:
    from numba import njit, prange, get_num_threads
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False
    prange = range

    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda f: f

    def get_num_threads():
        return 1


def _csr(A):
    A = A.tocsr()
    A.sort_indices()
    return A.indptr.astype(np.int64), A.indices.astype(np.int64)


# ---------------------------------------------------------------- bước đi ngẫu nhiên
@njit(cache=False)
def _is_neighbor(indptr, indices, u, v):
    lo, hi = indptr[u], indptr[u + 1]
    while lo < hi:
        mid = (lo + hi) // 2
        if indices[mid] < v:
            lo = mid + 1
        else:
            hi = mid
    return lo < indptr[u + 1] and indices[lo] == v


@njit(parallel=True)
def _walks(indptr, indices, starts, length, p, q, seed):
    out = np.full((len(starts), length), -1, dtype=np.int32)
    biased = p != 1.0 or q != 1.0
    top = max(1.0, 1.0 / p, 1.0 / q)
    for w in prange(len(starts)):
        np.random.seed((seed + w) % 2147483647)   # mỗi bước đi một mầm riêng: không phụ thuộc số luồng
        cur = starts[w]
        prev = -1
        out[w, 0] = cur
        for step in range(1, length):
            deg = indptr[cur + 1] - indptr[cur]
            if deg == 0:
                break
            while True:
                nxt = indices[indptr[cur] + np.random.randint(deg)]
                if not biased or prev < 0:
                    break
                # node2vec: lấy mẫu loại bỏ theo trọng số 1/p (quay lại), 1 (khoảng cách 1), 1/q (xa hơn)
                if nxt == prev:
                    weight = 1.0 / p
                elif _is_neighbor(indptr, indices, prev, nxt):
                    weight = 1.0
                else:
                    weight = 1.0 / q
                if np.random.random() * top < weight:
                    break
            prev = cur
            cur = nxt
            out[w, step] = cur
    return out


def random_walks(A, num_walks, length, seed, p=1.0, q=1.0):
    """Ma trận (num_walks*n x length); -1 là phần trống sau khi bước đi dừng (nút cô lập)."""
    indptr, indices = _csr(A)
    rng = np.random.default_rng(seed)
    starts = np.concatenate([rng.permutation(A.shape[0]) for _ in range(num_walks)]).astype(np.int64)
    return _walks(indptr, indices, starts, length, float(p), float(q), int(seed) * 1_000_003)


class _Corpus:
    """Đưa từng bước đi cho gensim, không tạo trước hàng trăm triệu đối tượng Python."""
    def __init__(self, walks):
        self.walks = walks

    def __iter__(self):
        for row in self.walks:
            yield row[row >= 0].tolist()


def skipgram(walks, n, dim, window, epochs, hs, seed, workers):
    import gensim
    from gensim.models import Word2Vec
    kw = dict(window=window, min_count=0, sg=1, hs=hs, negative=5, seed=seed, workers=workers)
    if int(gensim.__version__.split(".")[0]) >= 4:
        kw.update(vector_size=dim, epochs=epochs)
    else:
        kw.update(size=dim, iter=epochs)
    model = Word2Vec(_Corpus(walks), **kw)
    # nút không có trong bước đi nào (struc2vec bỏ nút cô lập) nhận vectơ 0
    return np.vstack([model.wv[i] if i in model.wv else np.zeros(dim) for i in range(n)]).astype(np.float32)


# Theo mặc định của mã tác giả dùng, trừ: số chiều DeepWalk đặt 128 theo bài báo (mã: 64) và Node2vec học 5 epoch
# (mã: 1 epoch, bị học thiếu rõ rệt trong thực nghiệm của nhóm).
DEEPWALK = dict(num_walks=10, length=40, window=5, epochs=5, hs=1)
NODE2VEC = dict(num_walks=10, length=80, window=10, epochs=5, hs=0)


def walk_embedding(A, seed, cfg, dim=128, workers=8, p=1.0, q=1.0):
    walks = random_walks(A, cfg["num_walks"], cfg["length"], seed, p, q)
    return skipgram(walks, A.shape[0], dim, cfg["window"], cfg["epochs"], cfg["hs"], seed, workers)


# ---------------------------------------------------------------- VERSE (chuyển từ src/verse.cpp của tác giả)
@njit(fastmath=True)
def _update(X, s, t, label, bias, lr):
    dim = X.shape[1]
    score = -bias
    for c in range(dim):
        score += X[s, c] * X[t, c]
    if score > 6.0:
        sig = 1.0
    elif score < -6.0:
        sig = 0.0
    else:
        sig = 1.0 / (1.0 + np.exp(-score))
    g = np.float32((label - sig) * lr)
    for c in range(dim):
        X[t, c] += g * X[s, c]
    for c in range(dim):
        X[s, c] += g * X[t, c]


@njit(parallel=True)
def _verse_train(X, indptr, indices, per_thread, threads, alpha, neg, lr, seed):
    n = X.shape[0]
    bias_pos = np.log(n)
    bias_neg = np.log(n / neg)
    for t in prange(threads):
        np.random.seed((seed * 1009 + t) % 2147483647)
        for _ in range(per_thread):
            u = np.random.randint(n)
            v = u
            while np.random.random() < alpha:          # điểm dừng của PageRank cá nhân hoá
                deg = indptr[v + 1] - indptr[v]
                if deg == 0:
                    break
                v = indices[indptr[v] + np.random.randint(deg)]
            _update(X, u, v, 1.0, bias_pos, lr)
            for _k in range(neg):
                _update(X, u, np.random.randint(n), 0.0, bias_neg, lr)


def verse(A, seed, dim=128, steps=10000, alpha=0.85, neg=3, lr=0.0025):
    """steps: số cập nhật trên mỗi nút (giống tham số -steps của verse.cpp). Nhiều luồng => không lặp lại tuyệt đối."""
    indptr, indices = _csr(A)
    n = A.shape[0]
    X = (np.random.default_rng(seed).random((n, dim)) - 0.5).astype(np.float32)
    threads = get_num_threads()
    _verse_train(X, indptr, indices, steps * n // threads, threads, alpha, neg, lr, int(seed))
    assert np.isfinite(X).all(), "VERSE phân kỳ (có NaN)."
    return X


# ---------------------------------------------------------------- chấm điểm
class Cosine:
    """Điểm = cosine của hai vectơ nhúng.

    degree: bậc trong đồ thị HUẤN LUYỆN. Nút bậc 0 không có thông tin nên vectơ = 0 (cosine 0 với mọi nút),
    giống tệp nhúng của tác giả (nút cô lập vắng mặt). Nút cô lập không được gán vectơ ngẫu nhiên.
    center: trừ vectơ trung bình trước khi chuẩn hoá (cần cho đầu ra sigmoid của SDNE, vốn nằm trong (0, 1)).
    """
    def __init__(self, X, degree=None, center=False):
        X = np.asarray(X, dtype=np.float64).copy()
        live = np.ones(len(X), bool) if degree is None else np.asarray(degree) > 0
        if center:
            X[live] -= X[live].mean(axis=0, keepdims=True)
        X[~live] = 0.0
        norm = np.linalg.norm(X, axis=1, keepdims=True)
        self.X = (X / np.maximum(norm, 1e-12)).astype(np.float32)
        self.extra_mb = self.X.nbytes / 1024**2

    def score_pairs(self, pairs):
        pairs = np.asarray(pairs)
        out = np.empty(len(pairs))
        for s in range(0, len(pairs), 100_000):
            part = pairs[s:s + 100_000]
            out[s:s + len(part)] = np.einsum("ij,ij->i", self.X[part[:, 0]], self.X[part[:, 1]])
        return out

    def columns(self, sources):
        return (self.X @ self.X[sources].T).astype(float)
