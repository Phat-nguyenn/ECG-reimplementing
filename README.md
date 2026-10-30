# ITMN trên ECG: train lại và suy luận bằng C

Đề tài tái hiện bài báo **ITMN (Inception Time Mamba Network)** phân loại ECG đa nhãn trên bộ dữ liệu PTB-XL, sau đó viết lại **phần suy luận bằng C thuần** (khoảng 470 dòng, không thư viện ngoài) và so sánh với Python trên cùng tập test.

Mã nguồn mô hình gốc: [tnquoc/ITMN](https://github.com/tnquoc/ITMN). Thư mục này chứa phần nhóm thực hiện thêm: kết quả train lại, chương trình C, công cụ xuất tham số và so sánh.

## Kết quả chính

| Nội dung | Kết quả |
|---|---|
| Train lại 6 tác vụ (super, sub, diag, form, rhythm, all) | TPR trung bình 75,47% (best_metric), chênh bài báo −0,62 điểm |
| Macro-AUC so với checkpoint của tác giả | 90,83 so với 91,06 (−0,23); rhythm cao hơn 1,08 |
| C so với Python (12 bộ trọng số, 706.660 xác suất) | Nhãn trùng 100%, lệch lớn nhất 1,3e-6, trung bình khoảng 5e-8 |
| Tốc độ C (CPU, 8 luồng) | khoảng 33–40 ms/mẫu |

Lưu ý khi đọc kết quả:

- `best_metric` được chọn theo TPR trên **tập test** (theo mã nguồn gốc), nên lạc quan hơn chọn theo validation (`best_loss`: TPR trung bình 72,83).
- Cột "AUC" trong mã nguồn gốc thực chất là AUC của **lớp cuối**; nhóm báo cáo thêm **macro-AUC** (trung bình AUC các lớp).
- Mỗi tác vụ chỉ train **một lần** (seed 42), nên chưa đo được độ dao động giữa các lần chạy.

## Cấu trúc thư mục

```
ITMN C/
├── itmn.c               Chương trình suy luận bằng C
├── itmn.exe             Bản biên dịch (Windows)
├── export_c.py          Chuyển checkpoint sang tệp .bin cho C
├── compare.py           So sánh C và Python (AUC, TPR, độ lệch xác suất)
├── results.csv          Kết quả so sánh, trọng số tác giả
├── results_own.csv      Kết quả so sánh, trọng số nhóm tự train
├── data/                Dữ liệu và trọng số của tác giả
│   └── super sub diag form rhythm all/
│       ├── weights.bin, weights_manifest.txt
│       ├── test_x.bin, test_y.bin          (test_x.bin không đưa lên GitHub)
│       └── probs_python.bin, probs_c.bin
├── data_own/            Như data/, dùng trọng số nhóm tự train
├── train_super ... train_all/
│   ├── best_loss_checkpoint.pth, best_metric_checkpoint.pth
│   └── history.pkl, loss.png, settings.txt, test_result.txt
└── figures/             Hình minh họa (loss_all.png)
```

## Quy trình 5 bước

1. **Checkpoint** `.pth` của tác giả hoặc của nhóm.
2. **Suy luận Python** (`infer_python.py`, chạy trên Kaggle): ghi `test_x`, `test_y`, `probs_python` dạng `.npy`. Script chạy cả Mamba gốc (CUDA) và RefMamba (PyTorch thuần) để kiểm chứng công thức Mamba.
3. **Xuất tham số** (`export_c.py`): tạo `weights.bin`, `test_x.bin`, `test_y.bin`, `probs_python.bin`. BatchNorm được gộp thành `x·scale + shift`; `A = −exp(A_log)` tính sẵn.
4. **Suy luận C** (`itmn.exe`): đọc `.bin`, ghi `probs_c.bin`.
5. **So sánh** (`compare.py`): ghi `results.csv` hoặc `results_own.csv`.

> `infer_python.py` chạy trong notebook Kaggle và không nằm trong thư mục này. Tệp `test_x.bin` (tín hiệu ECG đã lọc, 42–105 MB mỗi tác vụ) bị loại khỏi repo vì vượt giới hạn của GitHub; cần tạo lại ở bước 2–3 trước khi chạy bước 4 trên tập test đầy đủ.

## Biên dịch và chạy chương trình C

Biên dịch bằng GCC (MSYS2 trên Windows), bỏ `-fopenmp` nếu chỉ cần chạy 1 luồng:

```bash
gcc -O2 -fopenmp -o itmn itmn.c -lm
```

Chạy (cần có `test_x.bin` trong thư mục tác vụ):

```bash
./itmn data/super 20        # thử nhanh 20 mẫu, trọng số tác giả
./itmn data/super           # toàn bộ tập test
./itmn data_own/form        # trọng số nhóm tự train
```

Tính chỉ số so sánh:

```bash
python compare.py           # data/     -> results.csv
python compare.py data_own  # data_own/ -> results_own.csv
```

PowerShell, chạy cả 6 tác vụ:

```powershell
foreach ($t in "super","sub","diag","form","rhythm","all") { ./itmn data_own/$t }
```

## Định dạng `weights.bin`

Header 8 số `int32` (bắt đầu bằng mã `ITMN`), tiếp theo 111 tensor `float32` nối liền, kết thúc bằng mã `ITMN`. Nếu C đọc lệch dù chỉ một số, mã cuối không khớp và chương trình báo lỗi ngay. Thứ tự các tensor liệt kê trong `weights_manifest.txt` của từng thư mục.

## Kiểm chứng ba tầng

| Tầng | So sánh | Lệch lớn nhất |
|---|---|---|
| 1 | Mamba CUDA với RefMamba | 3,6e-7 |
| 2 | numpy đọc `weights.bin` với RefMamba | 1,8e-7 |
| 3 | Chương trình C với RefMamba (12 bộ trọng số) | 1,3e-6 |

Thí nghiệm cài lỗi cố ý (40 tín hiệu thử) cho thấy lỗi lập trình thật gây sai lệch từ 1e-2 trở lên, lớn hơn sai lệch quan sát được khoảng 100.000 lần.

## Hạn chế

- Bộ lọc Butterworth chưa có trong C: `test_x.bin` là tín hiệu đã lọc bằng Python.
- Chương trình C chỉ dùng float32; chưa dùng SIMD, chưa lượng tử hóa int8, chưa thử trên vi điều khiển hay FPGA.
- Chưa chạy các hàm mất mát khác (BCE, focal, CB, WBCE) và bộ dữ liệu CPSC2018.

## Thông tin

Nhóm đề tài, lớp VMTN2025, Trường ĐH Công nghệ Thông tin (UIT), ĐHQG TP.HCM.
Thành viên: [điền tên các thành viên]
