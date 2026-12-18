"""LINE (Tang và cộng sự, 2015) và SDNE (Wang và cộng sự, 2016) bằng PyTorch, chạy trên GPU nếu có.

Tham số được chọn bằng mô phỏng numpy trên HSS (một seed), không tinh chỉnh riêng cho từng mạng.
"""
import numpy as np
import torch
import torch.nn.functional as F

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _edges(A):
    A = A.tocoo()
    return torch.as_tensor(np.vstack([A.row, A.col]).astype(np.int64), device=DEVICE)   # cả hai chiều


def line(A, seed, dim=128, neg=5, lr=1e-3, max_steps=30_000, epochs=100):
    """Bậc một và bậc hai, mỗi phần dim/2 chiều, chuẩn hoá rồi ghép."""
    torch.manual_seed(seed)
    n, d = A.shape[0], dim // 2
    edges = _edges(A)
    E = edges.shape[1]
    batch = 1024 if E < 100_000 else 8192
    steps = int(min(max_steps, max(1000, epochs * E / batch)))
    noise = torch.as_tensor(np.diff(A.tocsr().indptr) ** 0.75, dtype=torch.float64, device=DEVICE)
    cdf = torch.cumsum(noise / noise.sum(), 0)

    first = torch.nn.Parameter((torch.rand(n, d, device=DEVICE) - 0.5) / d)
    second = torch.nn.Parameter((torch.rand(n, d, device=DEVICE) - 0.5) / d)
    context = torch.nn.Parameter(torch.zeros(n, d, device=DEVICE))
    opt = torch.optim.Adam([first, second, context], lr=lr)
    for _ in range(steps):
        pick = torch.randint(E, (batch,), device=DEVICE)
        i, j = edges[0, pick], edges[1, pick]
        k = torch.searchsorted(cdf, torch.rand(batch, neg, dtype=torch.float64, device=DEVICE)).clamp(max=n - 1)
        loss = 0.0
        for U, V in ((first, first), (second, context)):
            u = U[i]
            pos = (u * V[j]).sum(1)
            bad = torch.einsum("bd,bkd->bk", u, V[k])
            loss = loss - (F.logsigmoid(pos).sum() + F.logsigmoid(-bad).sum()) / batch
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return torch.cat([F.normalize(first), F.normalize(second)], 1).cpu().numpy()


def sdne(A, seed, dim=128, hidden=256, beta=10.0, alpha=10.0, lr=1e-3, epochs=200, max_steps=5000, half=128,
          weight_decay=1e-5, monitor=None, monitor_every=250, **_ignored):
    """Tự mã hoá hàng ma trận kề (bậc hai) + kéo hai đầu cạnh lại gần (bậc một).

    monitor(step, info, embed): gọi mỗi monitor_every bước; info có loss, first, second; embed() trả về nhúng hiện tại
    (dùng để theo dõi hiện tượng sụp đổ nhúng ở notebook 05). Tham số thừa (vd center) được bỏ qua.
    """
    torch.manual_seed(seed)
    A = A.tocsr()
    n = A.shape[0]
    indptr = torch.as_tensor(A.indptr.astype(np.int64), device=DEVICE)
    indices = torch.as_tensor(A.indices.astype(np.int64), device=DEVICE)
    degree = indptr[1:] - indptr[:-1]
    nodes = torch.nonzero(degree).flatten()

    sizes = [n, hidden, dim, hidden, n]
    layers = torch.nn.ModuleList([torch.nn.Linear(a, b) for a, b in zip(sizes[:-1], sizes[1:])]).to(DEVICE)
    for layer in layers:
        torch.nn.init.xavier_uniform_(layer.weight)
        torch.nn.init.zeros_(layer.bias)
    opt = torch.optim.Adam(layers.parameters(), lr=lr, weight_decay=weight_decay)

    def rows(ids):
        """Các hàng của ma trận kề dưới dạng đặc."""
        count = degree[ids]
        r = torch.repeat_interleave(torch.arange(len(ids), device=DEVICE), count)
        offset = torch.arange(int(count.sum()), device=DEVICE) - torch.repeat_interleave(torch.cumsum(count, 0) - count, count)
        x = torch.zeros(len(ids), n, device=DEVICE)
        x[r, indices[indptr[ids][r] + offset]] = 1.0
        return x

    def encode(x):
        return torch.sigmoid(layers[1](torch.sigmoid(layers[0](x))))

    def embed():
        with torch.no_grad():
            ids = torch.arange(n, device=DEVICE)
            return torch.cat([encode(rows(ids[s:s + 512])) for s in range(0, n, 512)]).cpu().numpy()

    per_epoch = max(1, int(np.ceil(len(nodes) / half)))
    steps = min(max_steps, epochs * per_epoch)
    order, at = None, per_epoch
    for step in range(steps):
        if at == per_epoch:
            order, at = nodes[torch.randperm(len(nodes), device=DEVICE)], 0
        u = order[at * half:(at + 1) * half]
        at += 1
        pick = torch.minimum((torch.rand(len(u), device=DEVICE) * degree[u]).long(), degree[u] - 1)
        v = indices[indptr[u] + pick]                      # một láng giềng ngẫu nhiên
        x = rows(torch.cat([u, v]))
        y = encode(x)
        out = torch.sigmoid(layers[3](torch.sigmoid(layers[2](y))))
        second = (((out - x) * (1 + (beta - 1) * x)) ** 2).sum(1).mean()
        first = ((y[:len(u)] - y[len(u):]) ** 2).sum(1).mean()
        loss = second + alpha * first
        opt.zero_grad()
        loss.backward()
        opt.step()
        if monitor is not None and (step % monitor_every == 0 or step == steps - 1):
            monitor(step, dict(loss=float(loss), first=float(first), second=float(second)), embed)
    return embed()


def gpu_peak_mb():
    return torch.cuda.max_memory_allocated() / 1024**2 if torch.cuda.is_available() else 0.0


def reset_gpu_peak():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
