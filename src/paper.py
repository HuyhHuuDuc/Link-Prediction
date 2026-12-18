"""Số liệu của bài báo Wu et al. (2022) (tệp Results.xlsx, Properties_of_Complex_Networks.xlsx do tác giả công bố)."""
import pandas as pd

import config as C

# ký hiệu mạng của dự án -> tên cột trong bảng "AUC Results"
PAPER_COL = {"AVG": "AVG", "DNC": "DNC", "PTY": "PTY", "HSS": "HSS", "USA": "USA", "UCI": "UCI", "ADO": "ADE", "FIG": "FGS"}
# tên phương pháp của dự án -> dòng trong bảng. Katz_0.01 / Katz_0.001: bài báo chỉ nêu một dòng "Katz".
PAPER_ROW = C.PAPER_ROW


def paper_auc():
    """DataFrame (phương pháp x mạng) AUC của bài báo, cột theo ký hiệu dự án."""
    import openpyxl
    ws = openpyxl.load_workbook(C.REFERENCE / "Results.xlsx", data_only=True)["AUC Results"]
    rows = list(ws.iter_rows(values_only=True))
    head = next(i for i, r in enumerate(rows) if r[0] == "Methods")
    cols = rows[head]
    data = {r[0]: r[1:] for r in rows[head + 1:] if r[0]}
    df = pd.DataFrame(data, index=cols[1:]).T.apply(pd.to_numeric, errors="coerce")
    inv = {v: k for k, v in PAPER_COL.items()}
    df = df[[c for c in df.columns if c in inv]].rename(columns=inv)
    return df[[c for c in C.CODES if c in df.columns]]


def paper_properties():
    import openpyxl
    ws = openpyxl.load_workbook(C.REFERENCE / "Properties_of_Complex_Networks.xlsx", data_only=True).worksheets[0]
    rows = list(ws.iter_rows(values_only=True))
    df = pd.DataFrame(rows[1:], columns=[c or f"c{i}" for i, c in enumerate(rows[0])])
    return df.set_index("Dataset")


def compare(ours, metric="AUC", protocol="repro"):
    """Bảng so sánh với bài báo: mỗi hàng (phương pháp, mạng), cột cua_nhom (trung bình các seed), bai_bao, lech."""
    P = paper_auc()
    g = ours[(ours.giao_thuc == protocol) & (ours.trang_thai == "OK")].groupby(["phuong_phap", "ky_hieu"])[metric].mean()
    rows = []
    for (method, net), value in g.items():
        row = PAPER_ROW.get(method)
        if row in P.index and net in P.columns and pd.notna(P.loc[row, net]):
            rows.append(dict(phuong_phap=method, ky_hieu=net, cua_nhom=value, bai_bao=P.loc[row, net],
                             lech=value - P.loc[row, net]))
    return pd.DataFrame(rows)
