"""Nạp dữ liệu thô (.mat của tác giả), làm sạch và tính thuộc tính cấu trúc mạng."""
import math

import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components, laplacian
from scipy.sparse.linalg import eigsh

import config as C


def raw_to_graph(path):
    """Đồ thị đơn, vô hướng, không trọng số, không khuyên (ma trận kề thưa CSR)."""
    raw = sp.csr_matrix(scipy.io.loadmat(str(path))["net"])
    A = ((raw != 0) + (raw != 0).T).astype(np.float64).tocsr()
    A.setdiag(0)
    A.eliminate_zeros()
    A.data[:] = 1.0
    A.sort_indices()
    return A


def build_processed(networks=None):
    """Làm sạch mọi mạng, lưu data/processed/<tên>.npz và trả về bảng đối chiếu |V|, |E|."""
    C.ensure_dirs()
    rows = []
    for d in networks or C.NETWORKS:
        A = raw_to_graph(C.DATA_RAW / d.mat)
        n, m = A.shape[0], A.nnz // 2
        deg = np.diff(A.indptr)
        sp.save_npz(C.PROCESSED / f"{d.name}.npz", A)
        rows.append(dict(ky_hieu=d.code, ten=d.name, nhom=d.group, so_nut=n, so_canh=m, nut_co_lap=int((deg == 0).sum()),
                         ti_le_nut_bac_1=float((deg == 1).mean()), khop_ky_vong=bool(n == d.n and m == d.m)))
    return pd.DataFrame(rows)


def load_graph(name):
    return sp.load_npz(C.PROCESSED / f"{name}.npz").tocsr()


def train_graph(edges, n):
    """Ma trận kề đối xứng từ danh sách cạnh (mỗi cạnh một lần)."""
    A = sp.csr_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n))
    A = (A + A.T).tocsr()
    A.data[:] = 1.0
    return A


def edge_list(A):
    U = sp.triu(A, k=1).tocoo()
    return np.column_stack([U.row, U.col]).astype(np.int64)


def properties(A, chunk=2000, ac2_max_nodes=30000):
    """Sáu thuộc tính của Wu et al. (2022), tính trên thành phần liên thông lớn nhất (khớp Bảng 3 của bài báo).

    AD bậc trung bình; CC phân cụm trung bình cục bộ (nút bậc < 2 tính 0); CC_global theo công thức (29);
    AC1 tương đồng bậc; PLE số mũ luật luỹ thừa; EDE entropy bậc chuẩn hoá; AC2 trị riêng nhỏ thứ hai của Laplace.
    """
    _, label = connected_components(A, directed=False)
    keep = np.flatnonzero(label == np.bincount(label).argmax())
    G = A[keep][:, keep].tocsr()
    n = G.shape[0]
    d = np.diff(G.indptr).astype(float)
    two_m = d.sum()
    closed = np.concatenate([np.asarray((G[i:i + chunk] @ G).multiply(G[i:i + chunk]).sum(axis=1)).ravel()
                             for i in range(0, n, chunk)])
    pairs = d * (d - 1)
    local = np.divide(closed, pairs, out=np.zeros(n), where=pairs > 0)
    rows, cols = G.nonzero()
    p = d / two_m
    out = dict(AD=two_m / n, CC=local.mean(), CC_global=closed.sum() / pairs.sum(),
               AC1=np.corrcoef(d[rows], d[cols])[0, 1],
               PLE=1 + n / np.log(d / d.min()).sum(),
               EDE=-(p * np.log(p)).sum() / math.log(n), AC2=np.nan)
    if n <= ac2_max_nodes:
        L = laplacian(G).tocsc().astype(float)
        vals = eigsh(L, k=2, sigma=-0.01, which="LM", return_eigenvectors=False)
        out["AC2"] = float(np.sort(vals)[1])
    return out
