"""Cấu hình chung của dự án (thực nghiệm B, tự chứa).

Mọi notebook đều `import config as C`. Thư mục gốc dự án là thư mục chứa `src/config.py`.

Biến môi trường (tuỳ chọn, để chạy thử nhanh):
    LP_SEEDS       = "142,143,144,145,146"  (mặc định 5 seed)
"""
import json
import os
from collections import namedtuple
from pathlib import Path


def _find_root():
    here = Path.cwd().resolve()
    for p in [here, *here.parents]:
        if (p / "src" / "config.py").exists():
            return p
    return Path(__file__).resolve().parents[1]


ROOT = _find_root()
DATA_RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
SPLITS = ROOT / "data" / "splits"
SCORES = ROOT / "scores"            # điểm từng cặp của từng lần chạy (để tính lại mọi chỉ số, bootstrap, kiểm định)
EMB = ROOT / "embeddings"
RESULTS = ROOT / "results"
RAWRES = RESULTS / "raw"            # kết quả thô từng lần chạy, mỗi notebook một tệp
DIAG = RESULTS / "khao_sat"
FIGURES = ROOT / "figures"
REFERENCE = ROOT / "reference"      # số liệu của tác giả bài báo (Results.xlsx, Properties...xlsx)


def ensure_dirs():
    for p in (PROCESSED, SPLITS, SCORES, EMB, RESULTS, RAWRES, DIAG, FIGURES):
        p.mkdir(parents=True, exist_ok=True)


# ----------------------------------------------------------------------------- mạng
Net = namedtuple("Net", "code name mat n m paper group")
# code: ký hiệu; name: tên dùng cho tệp; mat: tệp .mat gốc; n, m: số nút, số cạnh sau làm sạch (kiểm tra);
# paper: tên mạng trong bảng thuộc tính của bài báo; group: core
CORE = [
    Net("AVG", "advogato", "advogato.mat", 5155, 39285, "Advogato", "core"),
    Net("DNC", "dnc", "dnc.mat", 906, 10429, "DNC", "core"),
    Net("PTY", "pretty", "pretty.mat", 10680, 24316, "Pretty", "core"),
    Net("HSS", "hamster", "hamster.mat", 2426, 16630, "Hamsterster", "core"),
]

NETWORK_SET = "core"
NETWORKS = CORE      # bộ dữ liệu: 4 mạng nhỏ
CODES = [d.code for d in NETWORKS]
CORE_CODES = [d.code for d in CORE]

SEEDS = [int(s) for s in os.environ.get("LP_SEEDS", "142,143,144,145,146").split(",")]
PROTOCOLS = ("repro", "improve")     # repro: 90:10 (như bài báo); improve: 80:10:10 (có tập xác thực)

# Hai yếu tố của benchmark ICML 2025 (Aiyappa và cộng sự), tách riêng để đo từng tác động:
#   kiểu chia: "random" (như Wu) | "mst" (chỉ cắt cạnh ngoài một cây khung ngẫu nhiên, giữ liên thông)
#   kiểu âm  : "uniform" (đều trên cặp không kề) | "dc" (hiệu chỉnh bậc: hai đầu mút rút theo xác suất ~ bậc trong đồ thị HUẤN LUYỆN)
# tên giao thức -> (có tập xác thực, kiểu chia, kiểu âm). "repro" và "improve" giữ nguyên hành vi cũ.
PROTOCOL_SPEC = {
    "repro":          (False, "random", "uniform"),
    "repro_dc":       (False, "random", "dc"),
    "improve":        (True,  "random", "uniform"),
    "improve_dc":     (True,  "random", "dc"),
    "improve_mst":    (True,  "mst",    "uniform"),
    "improve_mst_dc": (True,  "mst",    "dc"),
}
EXTRA_PROTOCOLS = tuple(p for p in PROTOCOL_SPEC if p not in PROTOCOLS)
ALL_PROTOCOLS = tuple(PROTOCOL_SPEC)


def is_dc(protocol):
    return PROTOCOL_SPEC[protocol][2] == "dc"


def train_family(protocol):
    """Giao thức *_dc chỉ khác giao thức gốc ở cạnh âm; cạnh dương và đồ thị huấn luyện giống hệt (đã kiểm tra bằng
    tests/test_protocols.py). Nhúng chỉ phụ thuộc đồ thị huấn luyện nên dùng chung một tệp đệm: repro_dc -> repro, ..."""
    return protocol[:-3] if protocol.endswith("_dc") else protocol

# ----------------------------------------------------------------------------- đánh giá
TEST_FRAC = 0.1
RANK_QUERIES = 100        # số truy vấn xếp hạng (MRR, HR@K) CHUNG cho mọi phương pháp, để so sánh công bằng với GNN
RANK_CAND_FRAC = 0.1      # mỗi truy vấn xếp hạng đích thật giữa 10% x n ứng viên âm (như calhr.py của tác giả)
HARD_SEED_SHIFT = 9000

# ----------------------------------------------------------------------------- phương pháp
KATZ_BETAS = (0.01, 0.001)
LPI_EPS = 0.001
MF_REGS = (0.5, 1.0, 2.0, 5.0)
MF_MAX_EPOCHS = 60
MF_LR = 0.02

SDNE_DEFAULT = dict(alpha=10.0, beta=10.0, hidden=256, lr=1e-3, epochs=200, max_steps=5000, center=False)


def sdne_params():
    """Tham số SDNE: lấy kết quả khảo sát (notebook 05) nếu có, nếu không dùng mặc định."""
    f = DIAG / "sdne_best.json"
    p = dict(SDNE_DEFAULT)
    if f.exists():
        p.update(json.loads(f.read_text(encoding="utf-8")))
    return p


# ----------------------------------------------------------------------------- nhóm phương pháp (cho bảng, hình)
GROUP = {"CN": "Cục bộ", "Salton": "Cục bộ", "Jaccard": "Cục bộ", "AA": "Cục bộ", "RA": "Cục bộ", "PA": "Cục bộ",
         "LPI": "Đường đi", "Katz_0.01": "Đường đi", "Katz_0.001": "Đường đi", "ACT": "Đường đi",
         "MF": "Phân rã ma trận",
         "DeepWalk": "Nhúng nút", "Node2vec": "Nhúng nút", "VERSE": "Nhúng nút", "LINE": "Nhúng nút",
         "SDNE": "Nhúng nút", "Struc2vec": "Nhúng nút",
         "Node2vec-LR": "Nhúng nút + phân loại",                                                    # notebook 19
         "DGCNN": "Mạng nơ-ron đồ thị", "SEAL": "Mạng nơ-ron đồ thị", "NCNC": "Mạng nơ-ron đồ thị",
         "HSE-v1": "Đề xuất", "HSE-v1-cuc-bo": "Đề xuất", "HSE-v1-nhung": "Đề xuất",
         "HSE-v2": "Đề xuất", "HSE-v2-cuc-bo": "Đề xuất", "HSE-v2-lp3": "Đề xuất", "HSE-v2-LR": "Đề xuất",
         "HSE-v2-hard": "Đề xuất", "HSE-v1-unif": "Đề xuất", "HSE-v2-unif": "Đề xuất",
         "Null_tong_bac": "Null (chỉ bậc)", "Null_min_bac": "Null (chỉ bậc)",                       # notebook 14
         "GAE-chua-tinh": "GAE (tái cài đặt)", "GAE-tinh-chinh": "GAE (tái cài đặt)",                # notebook 17
         "GAE-tinh-chinh-unif": "GAE (tái cài đặt)", "HL-kieu-tinh-chinh": "GAE (tái cài đặt)"}
ORDER = list(GROUP)

# tên phương pháp của nhóm -> tên dòng trong Results.xlsx của tác giả (VERSE, NCNC, HSE: không có trong bài báo)
PAPER_ROW = {"CN": "CN", "Salton": "Salton", "Jaccard": "Jaccard", "AA": "AA", "RA": "RA", "PA": "PA",
             "LPI": "LocalP", "Katz_0.01": "Katz", "Katz_0.001": "Katz", "ACT": "ACT", "MF": "MF",
             "DeepWalk": "DeepWalk", "Node2vec": "Node2vec", "Struc2vec": "Struc2vec",
             "LINE": "LINE", "SDNE": "SDNE", "DGCNN": "DGCNN", "SEAL": "SEAL"}
