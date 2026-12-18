"""GAE/GCN tinh chỉnh kiểu Refined-GAE (Ma và cộng sự, CIKM 2025) và biến thể trọng số lan truyền học được kiểu HL-GNN
(Zhang và cộng sự, KDD 2024), bằng PyTorch thuần (không cần DGL, torch_geometric, torch_sparse, ogb).

ĐÂY LÀ BẢN TÁI CÀI ĐẶT THEO Ý TƯỞNG, KHÔNG PHẢI MÃ GỐC. Mã gốc của hai bài chỉ nhận dữ liệu OGB và không có giấy phép.
Các thành phần lấy từ mô tả của hai bài:
  * nhúng nút học được, khởi tạo trực giao (không dùng đặc trưng nút vì bốn mạng không có);
  * lan truyền tuyến tính  z = sum_l w_l (D^-1/2 A D^-1/2)^l E  (không phi tuyến giữa các tầng, kiểu LightGCN/SGC);
      - mode="gae": w_l bằng nhau và cộng phần dư E;
      - mode="hl" : w_l là tham số học được, khởi tạo theo PPR (kiểu HL-GNN);
  * bộ giải mã MLP nhiều tầng trên tích từng phần tử z_u * z_v (hoặc tích vô hướng nếu decoder="dot", dùng cho đường cơ sở "chưa tinh chỉnh");
  * tinh chỉnh siêu tham số theo AUC trên tập xác thực (lưới nhỏ thay cho tối ưu Bayes của bài gốc).
Cạnh âm khi huấn luyện lấy cùng phân phối với giao thức đánh giá (neg="match") hoặc cố định đều/hiệu chỉnh bậc.
Cạnh huấn luyện nằm trong đồ thị lan truyền (như bài gốc); dừng sớm theo xác thực để hạn chế nhớ thuộc.
"""
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn

from utils import fast_auc

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def norm_adj(A):
    A = sp.coo_matrix(A)
    d = np.asarray(A.sum(1)).ravel()
    inv = np.zeros_like(d, dtype=float)
    inv[d > 0] = d[d > 0] ** -0.5
    val = inv[A.row] * A.data * inv[A.col]
    idx = torch.as_tensor(np.vstack([A.row, A.col]).astype(np.int64))
    return torch.sparse_coo_tensor(idx, torch.as_tensor(val, dtype=torch.float32), A.shape).coalesce().to(DEVICE)


class Model(nn.Module):
    def __init__(self, n, dim, layers, mode, decoder, init, mlp_hidden, mlp_layers, dropout, alpha=0.5):
        super().__init__()
        e = torch.empty(n, dim)
        if init == "orth":
            nn.init.orthogonal_(e)
            e = e * (max(n, dim) / dim) ** 0.5            # hàng có chuẩn khoảng 1
        else:
            e = torch.randn(n, dim) * (1.0 / dim ** 0.5)
        self.emb = nn.Parameter(e)
        self.layers, self.mode, self.decoder = layers, mode, decoder
        if mode == "hl":
            w = torch.tensor([alpha * (1 - alpha) ** l for l in range(layers + 1)])
            self.w = nn.Parameter(w / w.sum())
        if decoder == "mlp":
            mods, d_in = [], dim
            for _ in range(mlp_layers - 1):
                mods += [nn.Linear(d_in, mlp_hidden), nn.ReLU(), nn.Dropout(dropout)]
                d_in = mlp_hidden
            mods += [nn.Linear(d_in, 1)]
            self.mlp = nn.Sequential(*mods)

    def encode(self, adj):
        h, outs = self.emb, [self.emb]
        for _ in range(self.layers):
            h = torch.sparse.mm(adj, h)
            outs.append(h)
        if self.mode == "hl":
            return sum(w * o for w, o in zip(self.w, outs))
        return self.emb + torch.stack(outs[1:]).mean(0) if self.layers else self.emb

    def decode(self, z, u, v):
        h = z[u] * z[v]
        return h.sum(1) if self.decoder == "dot" else self.mlp(h).squeeze(1)


def sample_negatives(rng, n, k, keys, p_cdf):
    """k cặp (u, v): hai đầu mút đều (p_cdf=None) hoặc rút theo xác suất ~ bậc huấn luyện; loại cạnh huấn luyện, vòng khuyên."""
    m = int(k * 1.3) + 16
    if p_cdf is None:
        u, v = rng.integers(n, size=m), rng.integers(n, size=m)
    else:
        u = np.minimum(np.searchsorted(p_cdf, rng.random(m)), n - 1)
        v = np.minimum(np.searchsorted(p_cdf, rng.random(m)), n - 1)
    ok = u != v
    q = np.minimum(u, v).astype(np.int64) * n + np.maximum(u, v)
    pos = np.searchsorted(keys, q)
    ok &= ~((pos < len(keys)) & (keys[np.minimum(pos, len(keys) - 1)] == q))
    return u[ok][:k], v[ok][:k]


GRID_GAE = [dict(layers=L, dropout=dp) for L in (1, 2, 3) for dp in (0.0, 0.3)]
GRID_HL = [dict(layers=L, dropout=dp) for L in (2, 4, 8) for dp in (0.0, 0.3)]


class GAEMethod:
    """Huấn luyện, tinh chỉnh theo xác thực; cung cấp score_pairs cho runner."""

    def __init__(self, A, seed, val_pairs=None, val_y=None, mode="gae", neg="uniform", deg_for_neg=None,
                 decoder="mlp", init="orth", dim=128, mlp_hidden=256, mlp_layers=3, lr=0.01, epochs=300,
                 patience=30, eval_every=5, grid=None):
        """neg: "uniform" hoặc "dc" (rút theo bậc huấn luyện). grid=None -> lưới mặc định theo mode; một phần tử -> không tinh chỉnh."""
        self.A = A.tocsr()
        n = self.A.shape[0]
        self.seed, self.chosen, self.trace = seed, None, []
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        self.adj = norm_adj(self.A)
        up = sp.triu(self.A, k=1).tocoo()
        self.pos = (torch.as_tensor(np.r_[up.row, up.col], device=DEVICE), torch.as_tensor(np.r_[up.col, up.row], device=DEVICE))
        keys = np.sort(up.row.astype(np.int64) * n + up.col)
        d = np.diff(self.A.indptr).astype(float) if deg_for_neg is None else np.asarray(deg_for_neg, float)
        cdf = None if neg == "uniform" else np.cumsum(d) / d.sum()
        grid = grid or (GRID_HL if mode == "hl" else GRID_GAE)
        best = (-1.0, None, None)
        for cfg in grid:
            score, state, cfg_used = self._fit(n, keys, cdf, mode, decoder, init, dim, mlp_hidden, mlp_layers, lr, epochs,
                                                patience, eval_every, val_pairs, val_y, cfg)
            self.trace.append(dict(cfg_used, val_auc=score))
            if score > best[0]:
                best = (score, state, cfg_used)
        self.chosen = dict(best[2], val_auc=best[0])
        self.model, self.z = best[1]
        self.extra_mb = torch.cuda.max_memory_allocated() / 1024 ** 2 if torch.cuda.is_available() else 0.0

    def _fit(self, n, keys, cdf, mode, decoder, init, dim, mlp_hidden, mlp_layers, lr, epochs, patience, eval_every,
             val_pairs, val_y, cfg):
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed + 101)
        model = Model(n, dim, cfg["layers"], mode, decoder, init, mlp_hidden, mlp_layers, cfg.get("dropout", 0.0)).to(DEVICE)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        k = len(self.pos[0])
        y = torch.cat([torch.ones(k), torch.zeros(k)]).to(DEVICE)
        have_val = val_pairs is not None
        best_auc, best_state, bad, best_z = -1.0, None, 0, None
        for ep in range(1, epochs + 1):
            model.train()
            nu, nv = sample_negatives(rng, n, k, keys, cdf)
            u = torch.cat([self.pos[0], torch.as_tensor(nu, device=DEVICE)])
            v = torch.cat([self.pos[1], torch.as_tensor(nv, device=DEVICE)])
            z = model.encode(self.adj)
            logit = model.decode(z, u, v)
            loss = nn.functional.binary_cross_entropy_with_logits(logit, y[:len(logit)])
            opt.zero_grad()
            loss.backward()
            opt.step()
            if have_val and (ep % eval_every == 0 or ep == epochs):
                auc = self._val_auc(model, val_pairs, val_y)
                if auc > best_auc:
                    best_auc, bad = auc, 0
                    best_state = {kk: vv.detach().clone() for kk, vv in model.state_dict().items()}
                else:
                    bad += eval_every
                    if bad >= patience:
                        break
        if have_val and best_state is not None:
            model.load_state_dict(best_state)
        elif not have_val:
            best_auc = float("nan")
        model.eval()
        with torch.no_grad():
            z = model.encode(self.adj)
        return best_auc if have_val else float("nan"), (model, z), dict(cfg, epochs_run=ep)

    @torch.no_grad()
    def _val_auc(self, model, pairs, y):
        model.eval()
        z = model.encode(self.adj)
        s = self._decode_pairs(model, z, pairs)
        return fast_auc(y, s)

    @staticmethod
    def _decode_pairs(model, z, pairs, chunk=200_000):
        pairs = np.asarray(pairs)
        out = []
        for s in range(0, len(pairs), chunk):
            u = torch.as_tensor(pairs[s:s + chunk, 0], device=DEVICE)
            v = torch.as_tensor(pairs[s:s + chunk, 1], device=DEVICE)
            out.append(model.decode(z, u, v).cpu().numpy())
        return np.concatenate(out)

    @torch.no_grad()
    def score_pairs(self, pairs):
        return self._decode_pairs(self.model, self.z, pairs).astype(float)
