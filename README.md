# ECG-reimplementing: Tái hiện ITMN và suy luận bằng C

Nhóm tái hiện bài báo **"Inception Time Mamba Network with Distribution Balanced Loss for Multi-Label ECG Classification"** (ITMN). Mã nguồn gốc ở [tnquoc/ITMN](https://github.com/tnquoc/ITMN).

Yêu cầu của giảng viên hướng dẫn: *hiểu mô hình trên Python → chạy riêng phần inference → lấy tham số ra → xây lại inference bằng C → kiểm tra trên cùng tập test với Python → báo cáo so sánh.*

## Quy trình

```
Checkpoint .pth (PyTorch)
   │  infer_python.py  (chạy trên Kaggle; Mamba viết lại bằng PyTorch thuần, CPU)
   ▼
test_x / test_y / probs_python (.npy)
   │  export_c.py
   ▼
weights.bin + test_x.bin + test_y.bin + probs_python.bin
   │  itmn.c  (C thuần, không cần thư viện ngoài)
   ▼
probs_c.bin  ──►  compare.py  ──►  results.csv
```

## Cấu trúc thư mục

| Đường dẫn | Nội dung |
|---|---|
| `ITMN-C/itmn.c` | Inference ITMN bằng C thuần (conv, BN, Inception, Mamba selective scan, sigmoid) |
| `ITMN-C/export_c.py` | Xuất trọng số từ `.pth` sang `weights.bin` (111 tensor float32) và dữ liệu test sang `.bin` |
| `ITMN-C/compare.py` | So sánh `probs_c.bin` với `probs_python.bin`, tính AUC, macro-AUC, TPR → `results.csv` |
| `ITMN-C/results.csv` | Kết quả so sánh C và Python cho 6 tác vụ (checkpoint của tác giả) |
| `ITMN-C/data/<tác_vụ>/` | `weights.bin`, `weights_manifest.txt`, `test_y.bin`, `probs_python.bin`, `probs_c.bin` |
| `ITMN-C/train_super/` | Kết quả **tự train lại** tác vụ super (50 epoch, DB loss): checkpoint, `loss.png`, `history.pkl`, cấu hình |

> **Không có `test_x.bin`** (khoảng 40–105 MB mỗi file, vượt giới hạn upload của GitHub). Để tạo lại: chạy `infer_python.py` rồi `export_c.py` trên Kaggle cho từng tác vụ.

## Chạy chương trình C

```bash
gcc -O2 -fopenmp -o itmn itmn.c -lm     # bỏ -fopenmp nếu chỉ chạy 1 luồng
./itmn data/super 20                     # thử nhanh 20 mẫu
./itmn data/super                        # toàn bộ tập test
python compare.py                        # tổng hợp kết quả ra results.csv
```

PowerShell (chạy cả 6 tác vụ):
```powershell
foreach ($t in "super","sub","diag","form","rhythm","all") { ./itmn data/$t }
```

## Kết quả 1: C và Python cho kết quả giống nhau (checkpoint của tác giả)

| Tác vụ | Số mẫu | Sai lệch lớn nhất | Trùng nhãn | AUC (theo code) | Macro-AUC | TPR |
|---|---|---|---|---|---|---|
| super | 2158 | 3,6e-07 | 100% | 0,9354 | 0,9256 | 0,8154 |
| sub | 2158 | 4,5e-07 | 100% | 0,9665 | 0,9223 | 0,7663 |
| diag | 2158 | 5,1e-07 | 100% | 0,9569 | 0,9247 | 0,7210 |
| form | 880 | 1,3e-06 | 100% | 0,9135 | 0,8585 | 0,5874 |
| rhythm | 2098 | 3,0e-07 | 100% | 0,9666 | 0,9243 | 0,9237 |
| all | 2198 | 6,6e-07 | 100% | 0,9861 | 0,9080 | 0,7521 |

AUC, macro-AUC và TPR của C **trùng hoàn toàn** với Python. Sai lệch xác suất chỉ ở mức làm tròn số thực float32.

## Kết quả 2: tự train lại tác vụ super (ITM + DB loss)

| Mô hình | AUC | TPR |
|---|---|---|
| Bài báo (Bảng 3) | 93,64 | 81,44 |
| Checkpoint của tác giả | 93,54 | 81,54 |
| Tự train: best_loss (epoch 8) | 92,97 | 77,66 |
| Tự train: best_metric (epoch 15) | 93,41 | 80,73 |

Cấu hình: 50 epoch, batch 64, lr 0,001, weight decay 1e-4, seed 42, GPU Tesla T4 (Kaggle), khoảng 80 phút.
Nhận xét: validation loss thấp nhất ở epoch 8. Sau epoch 15 (khi learning rate giảm 10 lần), mô hình **overfitting** rõ rệt (xem `train_super/loss.png`).

## Ghi chú về mã nguồn gốc

- "AUC" trong code của tác giả thực chất là **AUC của lớp cuối cùng**, không phải trung bình các lớp. Vì vậy nhóm báo cáo thêm macro-AUC.
- Checkpoint `best_metric` được chọn dựa trên TPR của **tập test**, nên con số báo cáo có phần lạc quan.

## Tiến độ

- [x] Inference Python và C cho cả 6 tác vụ (checkpoint của tác giả)
- [x] Train lại super
- [ ] Train lại form, sub, diag, all, rhythm
- [ ] Đưa checkpoint tự train qua quy trình C
- [ ] Báo cáo
