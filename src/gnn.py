"""DGCNN, SEAL và NCNC bằng PyTorch thuần (không cần torch_geometric hay torch_sparse).

DGCNN : mạng DGCNN trên đồ thị con bao quanh 1 bước, đặc trưng nút chỉ gồm nhãn DRNL.
SEAL  : như DGCNN, thêm vectơ Node2vec của từng nút (thiết lập SEAL mà bài báo Wu 2022 mô tả).
NCNC  : rút gọn từ mã GraphPKU/NeuralCommonNeighbor (một tầng GCN, một bước bổ sung hàng xóm chung).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from subgraphs import Extractor, MAX_Z

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def sample_non_edges(A, count, rng):
    """Cặp (u, v) khác nhau, không nối với nhau trong đồ thị huấn luyện."""
    n = A.shape[0]
    out = np.empty((0, 2), dtype=np.int64)
    while len(out) < count:
        p = rng.integers(n, size=(2 * (count - len(out)) + 16, 2))
        p = p[p[:, 0] != p[:, 1]]
        p = p[np.asarray(A[p[:, 0], p[:, 1]]).ravel() == 0]
        out = np.vstack([out, p])
    return out[:count]


# ================================================================ DGCNN / SEAL
def gcn_propagate(x, edge_index, num_nodes):
    """D^-1/2 (A + I) D^-1/2 x."""
    loop = torch.arange(num_nodes, device=x.device)
    src = torch.cat([edge_index[0], loop])
    dst = torch.cat([edge_index[1], loop])
    deg = torch.zeros(num_nodes, device=x.device).index_add_(0, dst, torch.ones_like(dst, dtype=torch.float))
    norm = (deg[src] * deg[dst]).rsqrt()
    return torch.zeros_like(x).index_add_(0, dst, x[src] * norm.unsqueeze(1))


class DGCNN(nn.Module):
    def __init__(self, k, hidden=32, layers=3, extra_dim=0):
        super().__init__()
        self.k = k
        self.z = nn.Embedding(MAX_Z, hidden)
        dims = [hidden + extra_dim] + [hidden] * layers + [1]
        self.convs = nn.ModuleList([nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:])])
        latent = hidden * layers + 1
        self.conv1 = nn.Conv1d(1, 16, latent, latent)
        self.conv2 = nn.Conv1d(16, 32, 5, 1)
        self.lin1 = nn.Linear((k // 2 - 5 + 1) * 32, 128)
        self.lin2 = nn.Linear(128, 1)

    def forward(self, z, edge_index, batch, graphs, extra=None):
        x = self.z(z)
        if extra is not None:
            x = torch.cat([x, extra], 1)
        outs = []
        for conv in self.convs:
            x = torch.tanh(conv(gcn_propagate(x, edge_index, len(z))))
            outs.append(x)
        x = torch.cat(outs, 1)
        # SortPooling: trong mỗi đồ thị, xếp nút theo kênh cuối, giữ k nút đầu (thiếu thì đệm 0)
        order = torch.argsort(x[:, -1], descending=True)
        order = order[torch.sort(batch[order], stable=True).indices]
        size = torch.bincount(batch, minlength=graphs)
        start = torch.cumsum(size, 0) - size
        rank = torch.arange(len(order), device=x.device) - start[batch[order]]
        keep = rank < self.k
        pooled = x.new_zeros(graphs, self.k, x.shape[1])
        pooled[batch[order][keep], rank[keep]] = x[order][keep]
        h = F.relu(self.conv1(pooled.reshape(graphs, 1, -1)))
        h = F.max_pool1d(h, 2, 2)
        h = F.relu(self.conv2(h)).reshape(graphs, -1)
        h = F.dropout(F.relu(self.lin1(h)), 0.5, self.training)
        return self.lin2(h).flatten()


def collate(graphs, features):
    nodes, edges, labels = zip(*graphs)
    size = np.array([len(v) for v in nodes])
    shift = np.cumsum(size) - size
    edge_index = torch.as_tensor(np.hstack([e + s for e, s in zip(edges, shift)]), device=DEVICE)
    z = torch.as_tensor(np.concatenate(labels), device=DEVICE)
    batch = torch.as_tensor(np.repeat(np.arange(len(size)), size), device=DEVICE)
    extra = None if features is None else features[torch.as_tensor(np.concatenate(nodes), device=DEVICE)]
    return z, edge_index, batch, len(size), extra


class SubgraphMethod:
    """Huấn luyện DGCNN/SEAL; cung cấp score_pairs và score_candidates cho evaluate.run."""
    def __init__(self, A, seed, features=None, max_train=20_000, epochs=10, batch=64, lr=1e-3, max_neighbors=50):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        self.extract = Extractor(A, max_neighbors, seed)
        self.batch = batch
        self.features = None if features is None else torch.as_tensor(features, dtype=torch.float, device=DEVICE)

        upper = np.column_stack(A.tocoo().nonzero())
        upper = upper[upper[:, 0] < upper[:, 1]]
        pos = upper[rng.permutation(len(upper))[:max_train]]
        neg = sample_non_edges(A, len(pos), rng)
        pairs = np.vstack([pos, neg])
        y = torch.as_tensor(np.r_[np.ones(len(pos)), np.zeros(len(neg))], dtype=torch.float, device=DEVICE)
        graphs = [self.extract(u, v) for u, v in pairs]
        sizes = sorted(len(g[0]) for g in graphs)
        k = max(10, sizes[int(np.ceil(0.6 * len(sizes))) - 1])             # 60% đồ thị con có ≤ k nút
        self.model = DGCNN(k, extra_dim=0 if features is None else self.features.shape[1]).to(DEVICE)
        opt = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.model.train()
        for _ in range(epochs):
            order = rng.permutation(len(pairs))
            for s in range(0, len(order), batch):
                idx = order[s:s + batch]
                out = self.model(*collate([graphs[i] for i in idx], self.features))
                loss = F.binary_cross_entropy_with_logits(out, y[torch.as_tensor(idx, device=DEVICE)])
                opt.zero_grad()
                loss.backward()
                opt.step()
        self.model.eval()

    @torch.no_grad()
    def score_pairs(self, pairs):
        out = []
        for s in range(0, len(pairs), 256):
            graphs = [self.extract(u, v) for u, v in pairs[s:s + 256]]
            out.append(self.model(*collate(graphs, self.features)).cpu())
        return torch.cat(out).numpy().astype(float)

    def score_candidates(self, x, nodes):
        return self.score_pairs(np.column_stack([np.full(len(nodes), x), nodes]))


# ================================================================ NCNC
class NCNC(nn.Module):
    def __init__(self, n, hidden=64, dropout=0.3, pt=0.5, scale=5.0, offset=3.0):
        super().__init__()
        self.pt, self.scale, self.offset = pt, scale, offset
        self.embedding = nn.Embedding(n, hidden)                  # mạng không có thuộc tính nút
        nn.init.orthogonal_(self.embedding.weight) if n <= 30_000 else nn.init.normal_(self.embedding.weight, std=0.1)
        self.conv = nn.Linear(hidden, hidden)
        self.norm = nn.LayerNorm(hidden)
        def mlp():
            return nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.Dropout(dropout), nn.ReLU(),
                                 nn.Linear(hidden, hidden))
        self.xcn, self.xij = mlp(), mlp()
        self.out = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.Dropout(dropout), nn.ReLU(),
                                 nn.Linear(hidden, 1))
        self.beta = nn.Parameter(torch.ones(1))
        self.dropout = dropout

    def encode(self, edge_index):
        x = F.dropout(self.embedding.weight, self.dropout, self.training)
        h = gcn_propagate(x, edge_index, len(x))
        return F.relu(self.norm(self.conv(h)))

    def head(self, h, i, j, common):
        return self.out(self.beta * self.xcn(common) + self.xij(h[i] * h[j])).flatten()


class NeighborIndex:
    """Danh sách kề lấy mẫu (tối đa `width` mỗi nút) và phép kiểm tra cạnh trên GPU."""
    def __init__(self, A, width, rng):
        A = A.tocsr()
        self.n = A.shape[0]
        degree = np.diff(A.indptr)
        row = np.repeat(np.arange(self.n), degree)
        order = np.lexsort((rng.random(A.nnz), row))            # xáo thứ tự trong từng hàng
        rank = np.arange(A.nnz) - np.repeat(A.indptr[:-1], degree)
        keep = rank < width
        table = np.full((self.n, width), -1, dtype=np.int64)
        table[row[keep], rank[keep]] = A.indices[order][keep]
        self.table = torch.as_tensor(table, device=DEVICE)
        self.degree = torch.as_tensor(degree.astype(np.int64), device=DEVICE)
        edge_index = np.vstack([row, A.indices]).astype(np.int64)
        edge_index = edge_index[:, np.lexsort((edge_index[1], edge_index[0]))]
        self.edge_index = torch.as_tensor(edge_index, device=DEVICE)
        self.keys = self.edge_index[0] * self.n + self.edge_index[1]    # đã sắp xếp

    def has_edge(self, keys, u, v):
        q = u * self.n + v
        at = torch.searchsorted(keys, q).clamp(max=len(keys) - 1)
        return keys[at] == q


def _take(valid, limit):
    """Chỉ số (hàng, cột) của tối đa `limit` phần tử True đầu tiên mỗi hàng."""
    return torch.nonzero(valid & (torch.cumsum(valid, 1) <= limit), as_tuple=True)


def ncnc_forward(model, index, keys, h, i, j, residual):
    """residual = số hàng xóm không chung mỗi phía được "bổ sung" (0 => NCN thuần)."""
    swap = index.degree[i] > index.degree[j]                   # i là đầu bậc nhỏ hơn: hàng xóm chung đầy đủ hơn
    i, j = torch.where(swap, j, i), torch.where(swap, i, j)

    def side(a, b):
        w = index.table[a]
        other = b[:, None].expand_as(w)
        valid = (w >= 0) & (w != other)
        safe = w.clamp(min=0)
        valid = valid & index.has_edge(keys, a[:, None].expand_as(w), safe)   # bỏ cạnh đã che
        linked = valid & index.has_edge(keys, other, safe)
        return safe, valid, linked

    wi, valid_i, common = side(i, j)
    total = h.new_zeros(len(i), h.shape[1])
    r, c = torch.nonzero(common, as_tuple=True)
    total = total.index_add(0, r, h[wi[r, c]])
    if residual > 0:
        wj, valid_j, common_j = side(j, i)
        for w, only, other in ((wi, valid_i & ~common, j), (wj, valid_j & ~common_j, i)):
            r, c = _take(only, residual)
            if len(r) == 0:
                continue
            nodes = w[r, c]
            with torch.no_grad():                                # xác suất cạnh (đầu kia, nút) do NCN dự đoán
                parts = [ncnc_forward(model, index, keys, h, other[r[s:s + 20_000]], nodes[s:s + 20_000], 0)
                         for s in range(0, len(r), 20_000)]
                p0 = torch.sigmoid(model.scale * (torch.cat(parts) - model.offset))
                p = model.pt * p0 / (model.pt * p0 + 1 - p0)
            total = total.index_add(0, r, p[:, None] * h[nodes])
    return model.head(h, i, j, total)


class NCNCMethod:
    def __init__(self, A, seed, hidden=64, lr=3e-3, width=64, train_residual=8, test_residual=32,
                 target_steps=1500, max_epochs=200, min_epochs=5):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        self.index = NeighborIndex(A, width, rng)
        self.test_residual = test_residual
        self.model = NCNC(A.shape[0], hidden).to(DEVICE)
        ix = self.index
        upper = ix.edge_index[:, ix.edge_index[0] < ix.edge_index[1]]
        E = upper.shape[1]
        batch = max(64, min(4096, E // 10))
        per_epoch = int(np.ceil(E / batch))
        epochs = int(min(max_epochs, max(min_epochs, np.ceil(target_steps / per_epoch))))
        opt = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.model.train()
        for _ in range(epochs):
            order = torch.randperm(E, device=DEVICE)
            neg = torch.as_tensor(sample_non_edges(A, E, rng).T, device=DEVICE)
            for s in range(0, E, batch):
                pick = order[s:s + batch]
                pos = upper[:, pick]
                # che chính các cạnh đang học khỏi đồ thị (target link removal)
                drop = torch.cat([pos[0] * ix.n + pos[1], pos[1] * ix.n + pos[0]])
                keep = ~torch.isin(ix.keys, drop)
                keys, edges = ix.keys[keep], ix.edge_index[:, keep]
                h = self.model.encode(edges)
                pairs = torch.cat([pos, neg[:, s:s + len(pick)]], 1)
                out = ncnc_forward(self.model, ix, keys, h, pairs[0], pairs[1], train_residual)
                y = torch.cat([torch.ones(len(pick), device=DEVICE), torch.zeros(len(pick), device=DEVICE)])
                loss = F.binary_cross_entropy_with_logits(out, y)
                opt.zero_grad()
                loss.backward()
                opt.step()
        self.model.eval()
        with torch.no_grad():
            self.h = self.model.encode(ix.edge_index)

    @torch.no_grad()
    def score_pairs(self, pairs):
        t = torch.as_tensor(np.ascontiguousarray(pairs), dtype=torch.long, device=DEVICE)
        out = [ncnc_forward(self.model, self.index, self.index.keys, self.h, t[s:s + 2048, 0], t[s:s + 2048, 1],
                            self.test_residual).cpu() for s in range(0, len(t), 2048)]
        return torch.cat(out).numpy().astype(float)

    def score_candidates(self, x, nodes):
        return self.score_pairs(np.column_stack([np.full(len(nodes), x), nodes]))
