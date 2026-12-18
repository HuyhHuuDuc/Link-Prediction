"""Tính, lưu đệm và chấm điểm các phương pháp nhúng nút (học trên ĐỒ THỊ HUẤN LUYỆN của từng lần chia).

Tệp đệm đặt theo họ giao thức (config.train_family): improve và improve_dc dùng chung một nhúng vì cùng đồ thị huấn luyện."""
import os

import numpy as np

import config as C
import embeddings


def cache_file(ctx, name):
    tag = name
    if name == "SDNE":                      # tham số SDNE thay đổi sau notebook 05 thì phải nhúng lại
        p = C.sdne_params()
        tag = f"SDNE_a{p['alpha']}_b{p['beta']}"
    return C.EMB / f"{ctx.net.name}_{tag}_{C.train_family(ctx.protocol)}_seed{ctx.seed}.npy"


def compute(ctx, name):
    """Nhúng 128 chiều. Lưu đệm vào embeddings/; xoá tệp đệm nếu đổi mã nhúng và muốn tính lại."""
    f = cache_file(ctx, name)
    if f.exists():
        return np.load(f)
    workers = os.cpu_count() or 4
    if name == "DeepWalk":
        X = embeddings.walk_embedding(ctx.A, ctx.seed, embeddings.DEEPWALK, workers=workers)
    elif name == "Node2vec":
        X = embeddings.walk_embedding(ctx.A, ctx.seed, embeddings.NODE2VEC, workers=workers, p=1.0, q=1.0)
    elif name == "VERSE":
        X = embeddings.verse(ctx.A, ctx.seed)
    elif name == "LINE":
        import deep_embeddings
        X = deep_embeddings.line(ctx.A, ctx.seed)
    elif name == "SDNE":
        import deep_embeddings
        p = C.sdne_params()
        X = deep_embeddings.sdne(ctx.A, ctx.seed, alpha=p["alpha"], beta=p["beta"], hidden=p["hidden"], lr=p["lr"],
                                 epochs=p["epochs"], max_steps=p["max_steps"])
    elif name == "Struc2vec":
        import struc2vec_nb
        X = struc2vec_nb.struc2vec(ctx.A, ctx.seed, K=2, dim=128, workers=workers, cand_limit=ctx.n - 1)
    else:
        raise ValueError(name)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.save(f, X.astype(np.float32))
    return X


def builder(name):
    """Hàm dựng cho runner.run: nhúng rồi chấm điểm bằng cosine (nút cô lập trong đồ thị huấn luyện có vectơ 0)."""
    def build(ctx):
        X = compute(ctx, name)
        center = bool(C.sdne_params().get("center")) if name == "SDNE" else False
        return embeddings.Cosine(X, degree=np.diff(ctx.A.indptr), center=center)
    return build
