# Notebook của thực nghiệm mới (Wu 2022 + giao thức ICML 2025)

Thư mục này gồm hai nhóm.

**Notebook 00–12: sao chép nguyên vẹn từ `Thực nghiệm B`** (không sửa). Chúng chạy hai giao thức cũ `repro` và `improve` (mặc định `C.PROTOCOLS`). Mã `src/` đã mở rộng nhưng cho kết quả giống hệt với hai giao thức này (kiểm tra bằng `tests/test_protocols.py`).
Lưu ý: notebook 00 xoá kết quả; đừng chạy khi đã có kết quả mới cần giữ.

**Notebook 13–18: viết mới** cho kế hoạch RQ1–RQ4.

| Notebook | Nội dung | Cần | Trạng thái |
|---|---|---|---|
| 13 | Dựng 6 giao thức, kiểm tra rò rỉ, chẩn đoán (nút cô lập, thành phần liên thông, lệch bậc, AUC của PA) | numpy, scipy | đã chạy đủ (4 mạng × 5 seed, tháng 12/2026) |
| 14 | RQ1 phần rẻ: CN, Salton, Jaccard, AA, RA, PA, LPI, Katz, ACT, MF + 2 đường null chỉ bậc, 6 giao thức; mức giảm AUC, phân rã kiểu chia / cạnh âm | numpy, scipy, sklearn | đã chạy đủ (4 mạng × 5 seed, tháng 12/2026) |
| 15 | RQ1/RQ2 nhúng: DeepWalk, Node2vec, VERSE trên 4 giao thức có xác thực | numba, gensim | đã chạy đủ (4 mạng × 5 seed, tháng 12/2026) |
| 16 | RQ3: khớp phân phối bậc, Φ(σ) so với AUC thật của PA, mô phỏng mô hình cấu hình, assortativity | numpy, scipy | đã chạy đủ (4 mạng × 5 seed, tháng 12/2026) |
| 17 | RQ4: GAE/HL tái cài đặt (`src/gae_refined.py`), so với CN và VERSE; chi phí SEAL và HSE-LP (tắt mặc định) | torch (GPU cho phần chi phí) | đã chạy đủ (4 mạng × 5 seed, tháng 12/2026) |
| 18 | Tổng hợp: bảng theo giao thức, mức giảm + bootstrap theo seed, phân rã, Kendall, hạng, Friedman, hình | pandas, scipy, matplotlib | đã chạy đủ (4 mạng × 5 seed, tháng 12/2026) |
| 19 | Độ đo bổ sung: AP, Precision@100, R-precision, AP với âm khó (tính từ `scores/`, không chạy lại phương pháp) và Node2vec + hồi quy logistic (dùng lại nhúng `embeddings/`) | numpy, scipy, sklearn (numba, gensim nếu thiếu nhúng) | chạy thử thật (DNC, 1 seed) |

## Mỗi notebook chạy riêng

Ô mã đầu tiên của mỗi notebook 01–18 là **ô thư viện**: import đúng các thư viện notebook đó cần (kể cả `numba`, `gensim`, `torch` khi mã trong `src/` dùng tới), in phiên bản, và báo rõ thư viện nào thiếu cùng lệnh `pip install -r requirements.txt`. Không còn notebook điều phối chung; mở notebook nào chạy notebook đó (Run All), miễn là đã có kết quả đầu vào của nó (bảng trên).
- `tests/test_thu_vien.py` (chạy `python -I tests/test_thu_vien.py`) kiểm tra mọi thư viện ngoài đều có trong `requirements.txt` và chỉ được import ở ô thư viện.
- Notebook 08 cần GPU CUDA; 05, 06, 17 chạy chậm trên CPU.

Thứ tự chạy thủ công: 01 → 13 → 14 → 15 → 16 → 17 → 18 (02–12 chỉ cần khi muốn tái lập các kết quả cũ). Chạy thử nhanh: đặt biến môi trường `LP_SEEDS=142`.

Các tệp kết quả mới: `results/raw/14_re.csv`, `15_nhung.csv`, `17_gae.csv`; `results/13_*`, `16_*`, `18_*`; hình trong `figures/`.

## Ghi chú sau đợt rà soát mã (dọn và tối ưu)

- **Hàm dùng chung chuyển vào `src/`** (trước đây chép lặp trong nhiều notebook): `report.show_tables`, `report.paired_drop`, `stats.bootstrap_table`. Notebook 03, 04, 06, 07, 08, 10, 11, 14, 15, 17, 18 gọi các hàm này; kết quả không đổi (notebook 14 chạy lại cho đúng từng chữ số với bản trước khi sửa).
- **Tên nhóm của phương pháp mới** (`Null_*`, `GAE-*`, `HL-*`) nay khai báo trong `config.GROUP`, không còn sửa `C.ORDER` lúc chạy.
- **Nhúng dùng chung giữa giao thức `*_dc` và giao thức gốc** (`config.train_family`): `improve` và `improve_dc`, `improve_mst` và `improve_mst_dc`, `repro` và `repro_dc` có cùng đồ thị huấn luyện, nên chỉ học một bộ nhúng. Giảm khoảng một nửa thời gian notebook 15. Tệp đệm cũ của `improve`/`repro` vẫn dùng được. Điều kiện này được kiểm tra bằng `tests/test_train_family.py`.
- **Notebook 17** ghi cấu hình đã chọn khi chạy (`results/17_cau_hinh_chon.csv`) thay vì huấn luyện lại ở mục 4.
- **Import thừa** đã bỏ khỏi mọi notebook và `src/`; ô khởi tạo mỗi notebook chỉ import những gì nó dùng (nếu thêm ô mới cần `os`, `time`, `json` hoặc `np` thì tự thêm).
- Kiểm tra: không còn import thừa và không còn tên chưa định nghĩa trong 19 notebook (bộ kiểm tra tự viết dựa trên `ast`, vì máy mình không có pyflakes). Đã chạy lại 01, 02, 03 (CN, PA, AA, Katz 0,01, MF), 13, 14, 16, 18 trên 2 mạng và 2 seed. Chưa chạy lại được 04–08, 10, 11, 12, 15, 17 (cần numba, gensim, torch hoặc kết quả của chúng); các ô sửa trong đó chỉ được kiểm tra cú pháp và tên.

**Chạy bổ sung (sau khi đã có kết quả 01–18).** Notebook 10 (đã mở rộng) chạy HSE-LP ở ba giao thức mới (khoảng 6 phút mỗi giao thức nếu đã có nhúng) và có thêm bảng so sánh, mức giảm AUC, chi phí; chạy sau 15 để dùng lại nhúng của họ `improve_mst`. Notebook 08 giờ chạy thêm `improve_dc` cho DGCNN, SEAL, NCNC (khoảng 2 giờ GPU; sửa `GNN_PROTOCOLS` ở ô 3 nếu muốn đổi). Dòng đã có được bỏ qua nên chạy lại chỉ làm phần mới; sau đó chạy lại 18.

## Bổ sung độ đo và bản chạy Kaggle (notebook 19)

Đề tài yêu cầu AUC, Average Precision, Precision@K và Node2Vec kết hợp bộ phân loại. Phần này **không chạy lại** thực nghiệm cũ:
- `src/metrics.py` thêm `average_precision`, `precision_at_k`, `extra_metrics` (không đổi `evaluate_scores`, nên các tệp `results/raw/*.csv` cũ giữ nguyên cột).
- `src/emb_classifier.py`: Node2vec-LR (Hadamard của nhúng Node2vec, hồi quy logistic học trên cặp xác thực, C chọn bằng kiểm định chéo 5 phần).
- `src/bo_sung.py`: chạy cả hai bước; dòng lệnh `python src/bo_sung.py` (không cần Jupyter).
- `kaggle/SNA_bo_sung_Kaggle.ipynb`: bản chạy trên Kaggle, hướng dẫn ở ô đầu và trong `kaggle/HUONG_DAN_KAGGLE.md`.
Kết quả mới: `results/19_*`, `results/raw/19_node2vec_lr.csv`, `scores/Node2vec-LR/`. Chạy lại 18 sau 19 để bảng tổng hợp có Node2vec-LR.
