"""Chạy một danh sách phương pháp trên các mạng, seed, giao thức; ghi NGAY từng dòng và điểm từng cặp.

Một "phương pháp" là một đối tượng có score_pairs(pairs) -> điểm của từng cặp (mảng k x 2), thuộc tính tuỳ chọn
extra_mb (bộ nhớ ngoài tầm tracemalloc). Hàm dựng nhận một Context (xem dưới) và trả về đối tượng phương pháp.

Chạy lại sẽ bỏ qua dòng đã có (khoá: ky_hieu, giao_thuc, tap, seed, phuong_phap). Lỗi của một lần chạy không làm hỏng cả
đợt: ghi vào results/raw/loi.log, in ra màn hình và đi tiếp.
Xoá tệp kết quả nếu đổi mã và muốn tính lại.
"""
import time
import tracemalloc
import traceback
from dataclasses import dataclass

import numpy as np
import pandas as pd

import config as C
import metrics
import ranking
from data import load_graph, train_graph
from splits import eligible, split_path

KEYS = ["ky_hieu", "giao_thuc", "tap", "seed", "phuong_phap"]
COLUMNS = KEYS + ["trang_thai", "AUC", "AUC_dudieukien", "n_pos_dudieukien", "n_neg_dudieukien", "AUC_kho",
                  "AUC_kho_dudieukien"] + ranking.METRIC_NAMES + \
          ["so_truy_van", "giay_dung", "giay", "giay_xep_hang", "MB_dinh"]
CHUNK = 200_000


@dataclass
class Context:
    net: object            # config.Net
    seed: int
    protocol: str          # khoá của config.PROTOCOL_SPEC
    split: dict            # nội dung tệp chia (train, val_*, test_*)
    A: object              # ma trận kề CSR của đồ thị HUẤN LUYỆN
    full: object           # ma trận kề CSR của đồ thị đầy đủ (chỉ để chọn mẫu âm/ứng viên, không dùng để học)

    @property
    def n(self):
        return self.A.shape[0]

    @property
    def val(self):
        """(cặp xác thực, nhãn) với âm đều; chỉ có ở giao thức improve."""
        pos, neg = self.split["val_pos"], self.split["val_neg"]
        return np.vstack([pos, neg]), np.r_[np.ones(len(pos)), np.zeros(len(neg))]


def score_in_chunks(method, pairs):
    out = [np.asarray(method.score_pairs(pairs[s:s + CHUNK]), dtype=float) for s in range(0, len(pairs), CHUNK)]
    return np.concatenate(out)


def peak_mb(fn):
    tracemalloc.start()
    fn()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return peak / 1024 ** 2


def done_keys(path):
    if not path.exists():
        return set()
    d = pd.read_csv(path, encoding="utf-8-sig")
    d = d[d.trang_thai.astype(str).isin(["OK"]) | d.trang_thai.astype(str).str.startswith("bo qua")]
    return set(map(tuple, d[KEYS].astype(str).values))


def _append(path, rows):
    pd.DataFrame(rows).reindex(columns=COLUMNS).to_csv(path, mode="a", header=not path.exists(), index=False,
                                                       encoding="utf-8-sig")


def score_path(method_name, net_name, protocol, seed):
    return C.SCORES / method_name / f"{net_name}_{protocol}_test_seed{seed}.npy"


def run(methods, networks, out_csv, seeds=None, protocols=None, skip=None, save_scores=True, rank_queries=None):
    """methods: [(tên, hàm dựng(ctx) -> phương pháp)]; skip(tên, n) -> chuỗi lý do nếu không chạy được."""
    C.ensure_dirs()
    out_csv = C.RAWRES / out_csv        # nếu truyền đường dẫn tuyệt đối thì dùng nguyên đường dẫn đó
    done = done_keys(out_csv)
    seeds, protocols = seeds or C.SEEDS, protocols or C.PROTOCOLS
    errors = []
    for net in networks:
        full = load_graph(net.name)
        t0 = time.time()
        for seed in seeds:
            for protocol in protocols:
                key = (net.code, protocol, "test", str(seed))
                todo = [(m, b) for m, b in methods if key + (m,) not in done]
                if not todo:
                    continue
                z = {k: v for k, v in np.load(split_path(net.name, protocol, seed)).items()}
                A = train_graph(z["train"], full.shape[0])
                ctx = Context(net, seed, protocol, z, A, full)
                pairs, y, n_pos, n_neg, n_hard = metrics.pair_layout(z)
                elig = eligible(z["train"], full.shape[0], pairs)
                part_key = f"{protocol}_test"
                queries = ranking.make_queries(z["test_pos"], seed, part_key, rank_queries)
                deg = np.asarray(A.sum(1)).ravel() if C.is_dc(protocol) else None    # ứng viên xếp hạng cũng hiệu chỉnh bậc ở giao thức *_dc
                cand, block = ranking.candidate_pairs(full, queries, seed, part_key, deg)
                for mname, build in todo:
                    reason = skip(mname, full.shape[0]) if skip else None
                    if reason:
                        _append(out_csv, [dict(ky_hieu=net.code, giao_thuc=protocol, tap="test", seed=seed,
                                               phuong_phap=mname, trang_thai="bo qua: " + reason)])
                        continue
                    try:
                        t = time.time()
                        method = build(ctx)
                        build_seconds = time.time() - t
                        t = time.time()
                        scores = score_in_chunks(method, pairs)
                        seconds = time.time() - t
                        mb = peak_mb(lambda: method.score_pairs(pairs[:2000])) + float(getattr(method, "extra_mb", 0.0))
                        row = dict(ky_hieu=net.code, giao_thuc=protocol, tap="test", seed=seed, phuong_phap=mname,
                                   trang_thai="OK")
                        row.update(metrics.evaluate_scores(scores, n_pos, n_neg, n_hard, elig))
                        t = time.time()
                        row.update(ranking.rank_metrics(score_in_chunks(method, cand), block))
                        row.update(so_truy_van=len(queries), giay_dung=build_seconds, giay=seconds,
                                   giay_xep_hang=time.time() - t, MB_dinh=mb)
                        if save_scores:
                            f = score_path(mname, net.name, protocol, seed)
                            f.parent.mkdir(parents=True, exist_ok=True)
                            np.save(f, scores)
                        _append(out_csv, [row])
                    except Exception as e:                       # noqa: BLE001 - ghi lại rồi chạy tiếp
                        msg = f"{net.code} {protocol} seed{seed} {mname}: {type(e).__name__}: {e}"
                        errors.append(msg)
                        print("LỖI", msg, flush=True)
                        with open(C.RAWRES / "loi.log", "a", encoding="utf-8") as f:
                            f.write(msg + "\n" + traceback.format_exc() + "\n")
        print(f"{net.code:4} xong sau {time.time() - t0:.1f} giây", flush=True)
    if errors:
        print(f"\n{len(errors)} lần chạy lỗi (chi tiết trong results/raw/loi.log); chạy lại ô này để thử lại.")
    return pd.read_csv(out_csv, encoding="utf-8-sig") if out_csv.exists() else pd.DataFrame(columns=COLUMNS)
