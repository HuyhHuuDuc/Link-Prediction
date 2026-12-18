"""Kiểm tra giả định của config.train_family: giao thức *_dc có đồ thị huấn luyện (và cạnh dương) giống hệt giao thức gốc.

Chạy: python -I tests/test_train_family.py   (từ thư mục code_nhom; cần data/splits do notebook 13 tạo)
Nếu kiểm tra này không đạt thì KHÔNG được dùng chung tệp nhúng giữa hai giao thức (sửa emb_methods.cache_file).
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config as C
import splits

KEYS = ("train", "val_pos", "test_pos")
bad = checked = 0
for net in C.NETWORKS:
    for seed in C.SEEDS:
        for protocol in C.ALL_PROTOCOLS:
            fam = C.train_family(protocol)
            if fam == protocol:
                continue
            a = np.load(splits.split_path(net.name, fam, seed))
            b = np.load(splits.split_path(net.name, protocol, seed))
            for k in KEYS:
                if k in a.files and not np.array_equal(a[k], b[k]):
                    bad += 1
                    print("KHÁC:", net.name, seed, fam, protocol, k)
            checked += 1
assert checked and not bad, f"{bad} khác biệt trong {checked} cặp"
print(f"ĐẠT: {checked} cặp (mạng, seed, giao thức) có train, val_pos, test_pos giống hệt giao thức gốc")
