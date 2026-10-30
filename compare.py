# So sánh kết quả C (probs_c.bin) với Python (probs_python.bin) trên cùng tập test.
# Cách chạy (trong thư mục ITMN C):
#   python compare.py            -> đọc data/      (trọng số tác giả)       -> ghi results.csv
#   python compare.py data_own   -> đọc data_own/  (trọng số nhóm tự train) -> ghi results_own.csv
# Chỉ cần numpy. Kết quả được in ra màn hình và lưu vào file CSV tương ứng.
import os, sys, struct, glob
import numpy as np


def load(path):
    raw = open(path, 'rb').read()
    nd = struct.unpack('<i', raw[:4])[0]
    shape = struct.unpack(f'<{nd}i', raw[4:4 + 4 * nd])
    return np.frombuffer(raw[4 + 4 * nd:], dtype='<f4').reshape(shape)


def auc(y, s):
    """Diện tích dưới đường ROC của 1 lớp (tính theo thứ hạng, có xử lý điểm bằng nhau)."""
    pos, neg = y == 1, y == 0
    if pos.sum() == 0 or neg.sum() == 0:
        return np.nan
    order = np.argsort(s, kind='mergesort'); ranks = np.empty(len(s)); i = 0
    ss = s[order]
    while i < len(s):
        j = i
        while j + 1 < len(s) and ss[j + 1] == ss[i]: j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1; i = j + 1
    return (ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * neg.sum())


def metrics(Y, P):
    per = np.array([auc(Y[:, k], P[:, k]) for k in range(Y.shape[1])])
    pred = P >= 0.5
    tpr = np.mean((pred & (Y == 1)).sum(1) / np.maximum((Y == 1).sum(1), 1))   # cách tính TPR của code tác giả
    return dict(auc_code=per[-1],            # AUC "theo code tác giả" = AUC lớp cuối
                auc_macro=np.nanmean(per),   # macro-AUC thật (trung bình các lớp)
                tpr=tpr)


base = sys.argv[1].rstrip('/\\') if len(sys.argv) > 1 else 'data'          # thư mục dữ liệu, mặc định 'data'
out_csv = 'results.csv' if base == 'data' else 'results_' + base.replace('data_', '') + '.csv'
print(f'Thư mục: {base}/  ->  {out_csv}')

rows = []
order = ['super', 'sub', 'diag', 'form', 'rhythm', 'all']
dirs = sorted(glob.glob(os.path.join(base, '*', '')), key=lambda d: order.index(os.path.basename(d[:-1])) if os.path.basename(d[:-1]) in order else 99)
print(f'{"Tác vụ":8s} {"Số mẫu":>7s} {"Lệch max":>10s} {"Giống":>9s} | {"AUC(code) Py / C":>18s} | {"macro-AUC Py / C":>18s} | {"TPR Py / C":>16s}')
for d in dirs:
    task = os.path.basename(d[:-1])
    if not os.path.exists(d + 'probs_c.bin'):
        print(f'{task:8s} (chưa có probs_c.bin - hãy chạy itmn cho tác vụ này)'); continue
    Pc, Pp, Y = load(d + 'probs_c.bin'), load(d + 'probs_python.bin'), load(d + 'test_y.bin')
    n = len(Pc); Pp, Y = Pp[:n], Y[:n]
    diff = np.abs(Pc - Pp).max(); same = ((Pc >= .5) == (Pp >= .5)).mean() * 100
    mp, mc = metrics(Y, Pp), metrics(Y, Pc)
    print(f'{task:8s} {n:7d} {diff:10.2e} {same:8.4f}% | {mp["auc_code"]:.4f} / {mc["auc_code"]:.4f}   | '
          f'{mp["auc_macro"]:.4f} / {mc["auc_macro"]:.4f}   | {mp["tpr"]:.4f} / {mc["tpr"]:.4f}')
    rows.append([task, n, diff, same, mp['auc_code'], mc['auc_code'], mp['auc_macro'], mc['auc_macro'], mp['tpr'], mc['tpr']])

with open(out_csv, 'w', encoding='utf-8') as f:
    f.write('task,n_samples,max_abs_diff,agree_percent,auc_code_python,auc_code_c,macro_auc_python,macro_auc_c,tpr_python,tpr_c\n')
    for r in rows:
        f.write(','.join(str(v) for v in r) + '\n')
print(f'\nĐã lưu bảng vào {out_csv}')
