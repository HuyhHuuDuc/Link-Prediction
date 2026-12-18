"""Thống kê so sánh: bootstrap ghép cặp theo cặp nút kiểm tra, Wilcoxon + Holm theo mạng, hạng trung bình, Friedman."""
import numpy as np
import pandas as pd
from scipy import stats as st

import config as C
from runner import score_path
from splits import split_path
from metrics import pair_layout
from scipy.stats import rankdata


def load_scores(method, net, protocol, seed):
    f = score_path(method, net.name, protocol, seed)
    return np.load(f) if f.exists() else None


def paired_bootstrap(method_a, method_b, net, protocol="improve", seeds=None, n_boot=1000, part="all", seed=0):
    """Hiệu AUC(a) - AUC(b) trên một mạng: lấy lại mẫu cặp nút (cùng chỉ số cho cả hai phương pháp) trong từng seed,
    rồi lấy trung bình theo seed. Trả về (hiệu quan sát, khoảng 95 %, p hai phía xấp xỉ), hoặc None nếu thiếu điểm.

    part: "all" = dương + âm đều; "hard" = dương + âm khó.
    """
    seeds = seeds or C.SEEDS
    rng = np.random.default_rng(seed)
    data = []
    for s in seeds:
        a, b = load_scores(method_a, net, protocol, s), load_scores(method_b, net, protocol, s)
        if a is None or b is None:
            return None
        z = np.load(split_path(net.name, protocol, s))
        _, _, n_pos, n_neg, n_hard = pair_layout(z)
        neg = slice(n_pos, n_pos + n_neg) if part == "all" else slice(n_pos + n_neg, n_pos + n_neg + n_hard)
        data.append((a[:n_pos], a[neg], b[:n_pos], b[neg]))

    def mean_diff(idx_p, idx_n):
        out = []
        for (ap, an, bp, bn), (ip, in_) in zip(data, zip(idx_p, idx_n)):
            out.append(_auc2(ap[ip], an[in_]) - _auc2(bp[ip], bn[in_]))
        return float(np.mean(out))

    obs = mean_diff([np.arange(len(d[0])) for d in data], [np.arange(len(d[1])) for d in data])
    boots = np.empty(n_boot)
    for i in range(n_boot):
        ip = [rng.integers(0, len(d[0]), len(d[0])) for d in data]
        in_ = [rng.integers(0, len(d[1]), len(d[1])) for d in data]
        boots[i] = mean_diff(ip, in_)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p = min(1.0, 2 * min((boots <= 0).mean(), (boots >= 0).mean()) + 1.0 / n_boot)
    return obs, (lo, hi), p


def _auc2(pos, neg):
    r = rankdata(np.r_[pos, neg])
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def holm(pvalues):
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def average_ranks(table):
    """table: DataFrame (phương pháp x mạng) của một chỉ số, càng cao càng tốt. Hạng 1 = tốt nhất."""
    return table.rank(axis=0, ascending=False, method="average").mean(axis=1).sort_values()


def friedman(table):
    t = table.dropna(axis=0)
    if t.shape[1] < 3 or t.shape[0] < 3:
        return float("nan"), float("nan")
    s = st.friedmanchisquare(*[t.iloc[i].values for i in range(len(t))])
    return float(s.statistic), float(s.pvalue)


def wilcoxon_vs(table, reference, methods=None):
    """So từng phương pháp với `reference` qua các mạng (kiểm định hạng dấu hai phía) rồi hiệu chỉnh Holm."""
    rows = []
    for m in methods or [m for m in table.index if m != reference]:
        d = (table.loc[m] - table.loc[reference]).dropna()
        if len(d) < 3 or (d == 0).all():
            continue
        s = st.wilcoxon(d, zero_method="wilcox")
        rows.append(dict(phuong_phap=m, so_mang=len(d), hieu_tb=d.mean(), p=s.pvalue,
                         thang=int((d > 0).sum()), thua=int((d < 0).sum())))
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = holm(out["p"].values)
    return out


def bootstrap_table(pairs, networks=None, protocols=("improve",), parts=("all", "hard"), n_boot=500):
    """Bootstrap ghép cặp cho nhiều cặp phương pháp x mạng x giao thức x loại cạnh âm.

    parts: "all" = âm đều (hoặc hiệu chỉnh bậc, tuỳ giao thức); "hard" = âm khó. Cặp thiếu điểm đã lưu thì bỏ qua.
    Trả về DataFrame: a, b, giao_thuc, ky_hieu, cap_am, hieu_AUC, cl_95_duoi, cl_95_tren, p_bootstrap, khac_0.
    """
    rows = []
    for a, b in pairs:
        for protocol in protocols:
            for net in networks or C.NETWORKS:
                for part in parts:
                    r = paired_bootstrap(a, b, net, protocol, part=part, n_boot=n_boot)
                    if r:
                        rows.append(dict(a=a, b=b, giao_thuc=protocol, ky_hieu=net.code, cap_am="khó" if part == "hard" else ("hiệu chỉnh bậc" if C.is_dc(protocol) else "đều"),
                                         hieu_AUC=r[0], cl_95_duoi=r[1][0], cl_95_tren=r[1][1], p_bootstrap=r[2]))
    out = pd.DataFrame(rows)
    if len(out):
        out["khac_0"] = (out.cl_95_duoi > 0) | (out.cl_95_tren < 0)
    return out
