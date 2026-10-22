# Bước 3: xuất trọng số + dữ liệu test ra file .bin cho chương trình C.
# Cách chạy: python export_c.py <tác_vụ> <checkpoint.pth>
# Cần chạy infer_python.py (Ô 17) trước, vì script này dùng test_x.npy, test_y.npy, probs_python.npy do nó tạo ra.
import sys, os, math, struct
import numpy as np

MAGIC = 0x4E4D5449          # 4 byte 'ITMN' để C kiểm tra đúng loại file
VERSION = 1
BLOCKS = [0, 1, 3, 4, 6]    # vị trí 5 khối ITM trong model.layers (2 và 5 là MaxPool, không có trọng số)
D_STATE, D_CONV, EXPAND, EPS_BN = 16, 4, 2, 1e-5


def f32(a):
    return np.ascontiguousarray(np.asarray(a, dtype=np.float32))


def bn_fold(sd, p):
    """BatchNorm lúc inference: y = x*scale + shift (gộp 4 tham số thành 2)."""
    w, b = sd[p + '.weight'].astype(np.float64), sd[p + '.bias'].astype(np.float64)
    m, v = sd[p + '.running_mean'].astype(np.float64), sd[p + '.running_var'].astype(np.float64)
    scale = w / np.sqrt(v + EPS_BN)
    return f32(scale), f32(b - m * scale)


def tensor_list(sd, d_model):
    """Danh sách (tên, mảng) theo ĐÚNG thứ tự mà chương trình C sẽ đọc."""
    T = []
    add = lambda name, a: T.append((name, f32(a)))

    # Encoder: Conv1d(12 -> d, k=1) + BatchNorm
    add('encoder.conv.W', sd['encoder.0.weight'][:, :, 0])       # (d, 12)
    add('encoder.conv.b', sd['encoder.0.bias'])                   # (d)
    s, h = bn_fold(sd, 'encoder.1'); add('encoder.bn.scale', s); add('encoder.bn.shift', h)

    for i in BLOCKS:
        p = f'layers.{i}'
        # Chiếu kênh: Conv1d(k=1) + BatchNorm
        add(f'{p}.proj.W', sd[f'{p}.conv.0.weight'][:, :, 0])     # (out, in)
        add(f'{p}.proj.b', sd[f'{p}.conv.0.bias'])                # (out)
        s, h = bn_fold(sd, f'{p}.conv.1'); add(f'{p}.proj.bn.scale', s); add(f'{p}.proj.bn.shift', h)

        # Nhánh Inception
        q = f'{p}.inception_block'
        add(f'{q}.bottleneck.W', sd[f'{q}.bottleneck.weight'][:, :, 0])   # (D/4, D)
        add(f'{q}.conv1.W', sd[f'{q}.conv1.weight'][:, :, 0])             # (D/4, D)  sau MaxPool(3)
        add(f'{q}.conv2.W', sd[f'{q}.conv2.weight'])                      # (D/4, D/4, 9)
        add(f'{q}.conv3.W', sd[f'{q}.conv3.weight'])                      # (D/4, D/4, 19)
        add(f'{q}.conv4.W', sd[f'{q}.conv4.weight'])                      # (D/4, D/4, 39)
        s, h = bn_fold(sd, f'{q}.bn'); add(f'{q}.bn.scale', s); add(f'{q}.bn.shift', h)

        # Nhánh Mamba
        m = f'{p}.mamba_block'
        add(f'{m}.rms.w', sd[f'{m}.norm.weight'])                         # (D)
        x = f'{m}.mixer'
        add(f'{x}.in_proj.W', sd[f'{x}.in_proj.weight'])                  # (2*Di, D)
        add(f'{x}.conv1d.W', sd[f'{x}.conv1d.weight'][:, 0, :])           # (Di, 4)
        add(f'{x}.conv1d.b', sd[f'{x}.conv1d.bias'])                      # (Di)
        add(f'{x}.x_proj.W', sd[f'{x}.x_proj.weight'])                    # (R + 2N, Di)
        add(f'{x}.dt_proj.W', sd[f'{x}.dt_proj.weight'])                  # (Di, R)
        add(f'{x}.dt_proj.b', sd[f'{x}.dt_proj.bias'])                    # (Di)
        add(f'{x}.A', -np.exp(sd[f'{x}.A_log'].astype(np.float32)))       # (Di, N)  tính sẵn A = -exp(A_log)
        add(f'{x}.D', sd[f'{x}.D'])                                       # (Di)
        add(f'{x}.out_proj.W', sd[f'{x}.out_proj.weight'])                # (D, Di)

    add('classifier.W', sd['classifier.weight'])                          # (K, 2d)
    add('classifier.b', sd['classifier.bias'])                            # (K)
    return T


def write_weights(path, T, d_model, n_classes, seq_len=1000, in_ch=12):
    header = [MAGIC, VERSION, d_model, n_classes, in_ch, seq_len, D_STATE, D_CONV]
    lines, offset = [], 0
    with open(path, 'wb') as f:
        f.write(struct.pack('<8i', *header))
        for name, a in T:
            f.write(a.astype('<f4').tobytes())
            lines.append(f'{name:55s} shape={str(a.shape):18s} offset={offset:8d} count={a.size}')
            offset += a.size
        f.write(struct.pack('<i', MAGIC))       # dấu kết thúc: C kiểm tra đã đọc đủ, không lệch
    return lines, offset


def write_array(path, a):
    """File .bin: [số chiều][kích thước từng chiều][dữ liệu float32]."""
    a = f32(a)
    with open(path, 'wb') as f:
        f.write(struct.pack('<i', a.ndim)); f.write(struct.pack(f'<{a.ndim}i', *a.shape))
        f.write(a.astype('<f4').tobytes())


# ---------- Tự kiểm tra: đọc lại weights.bin và chạy 1 mẫu bằng numpy ----------
def read_weights(path):
    raw = open(path, 'rb').read()
    h = struct.unpack('<8i', raw[:32])
    assert h[0] == MAGIC and h[1] == VERSION, 'Sai định dạng file'
    data = np.frombuffer(raw[32:-4], dtype='<f4')
    assert struct.unpack('<i', raw[-4:])[0] == MAGIC, 'Thiếu dấu kết thúc'
    return dict(d_model=h[2], n_classes=h[3], in_ch=h[4], seq_len=h[5], d_state=h[6], d_conv=h[7]), data


class Reader:
    def __init__(self, data): self.data, self.pos = data, 0
    def take(self, *shape):
        n = int(np.prod(shape)); a = self.data[self.pos:self.pos + n].reshape(shape); self.pos += n; return a


def np_forward(cfg, data, x):
    """Suy luận 1 mẫu, x: (L, 12). Viết bằng numpy, đọc trọng số theo đúng thứ tự như C."""
    r = Reader(data)
    d, K, N, DC = cfg['d_model'], cfg['n_classes'], cfg['d_state'], cfg['d_conv']
    relu = lambda z: np.maximum(z, 0)
    silu = lambda z: z / (1 + np.exp(-z))
    softplus = lambda z: np.where(z > 20, z, np.log1p(np.exp(np.minimum(z, 20))))

    def conv_same(xin, W):                        # xin: (Cin, L), W: (Cout, Cin, k)
        k = W.shape[2]; pad = (k - 1) // 2; L = xin.shape[1]
        xp = np.pad(xin, ((0, 0), (pad, pad)))
        out = np.zeros((W.shape[0], L), np.float32)
        for j in range(k):
            out += W[:, :, j] @ xp[:, j:j + L]
        return out

    def bn(z, s, h): return z * s[:, None] + h[:, None]

    h = x.T.astype(np.float32)                    # (12, L)
    W, b = r.take(d, 12), r.take(d); s, sh = r.take(d), r.take(d)
    h = bn(W @ h + b[:, None], s, sh)

    chans = [(d, d), (d, d), None, (d, d), (d, d), None, (d, 2 * d)]
    for c in chans:
        if c is None:                             # MaxPool(2, 2)
            h = np.maximum(h[:, 0::2], h[:, 1::2]); continue
        cin, D = c; q = D // 4; L = h.shape[1]
        Di = EXPAND * D; R = math.ceil(D / 16)
        W, b = r.take(D, cin), r.take(D); s, sh = r.take(D), r.take(D)
        h = bn(W @ h + b[:, None], s, sh)         # (D, L)
        # Inception
        Wb, W1 = r.take(q, D), r.take(q, D)
        W2, W3, W4 = r.take(q, q, 9), r.take(q, q, 19), r.take(q, q, 39)
        s, sh = r.take(D), r.take(D)
        hp = np.pad(h, ((0, 0), (1, 1)), constant_values=-np.inf)
        mp = np.maximum(np.maximum(hp[:, :-2], hp[:, 1:-1]), hp[:, 2:])
        bot = Wb @ h
        inc = np.concatenate([W1 @ mp, conv_same(bot, W2), conv_same(bot, W3), conv_same(bot, W4)])
        x1 = relu(bn(inc, s, sh))
        # Mamba
        rw = r.take(D)
        Win = r.take(2 * Di, D); Wc, bc = r.take(Di, DC), r.take(Di)
        Wx = r.take(R + 2 * N, Di); Wdt, bdt = r.take(Di, R), r.take(Di)
        A, Dv, Wout = r.take(Di, N), r.take(Di), r.take(D, Di)
        u = h.T                                   # (L, D)
        u = u / np.sqrt((u ** 2).mean(1, keepdims=True) + 1e-5) * rw
        xz = u @ Win.T; xs, z = xz[:, :Di], xz[:, Di:]
        xpad = np.vstack([np.zeros((DC - 1, Di), np.float32), xs])
        xc = sum(xpad[j:j + L] * Wc[:, j] for j in range(DC)) + bc
        xc = silu(xc)
        dbc = xc @ Wx.T; dt, Bm, Cm = dbc[:, :R], dbc[:, R:R + N], dbc[:, R + N:]
        delta = softplus(dt @ Wdt.T + bdt)        # (L, Di)
        st = np.zeros((Di, N), np.float32); y = np.zeros((L, Di), np.float32)
        for t in range(L):
            st = np.exp(delta[t][:, None] * A) * st + (delta[t] * xc[t])[:, None] * Bm[t][None, :]
            y[t] = st @ Cm[t]
        y = (y + xc * Dv) * silu(z)
        x2 = relu((y @ Wout.T).T)                 # (D, L)
        h = x1 + x2
    feat = h.mean(1)
    Wc, bc = r.take(K, 2 * d), r.take(K)
    assert r.pos == len(data), f'Đọc lệch: {r.pos} != {len(data)}'
    return 1 / (1 + np.exp(-(Wc @ feat + bc)))


if __name__ == '__main__':
    import torch
    exp, ckpt = sys.argv[1], sys.argv[2]
    out = f'/kaggle/working/c_export/{exp}'
    for f in ['test_x.npy', 'test_y.npy', 'probs_python.npy']:
        assert os.path.exists(f'{out}/{f}'), f'Thiếu {out}/{f}: hãy chạy Ô 17 (infer_python.py) cho tác vụ {exp} trước'

    sd = {k: v.float().cpu().numpy() for k, v in
          torch.load(ckpt, map_location='cpu', weights_only=False)['model_state_dict'].items()
          if not k.endswith('num_batches_tracked')}
    d_model = sd['encoder.0.weight'].shape[0]
    n_classes = sd['classifier.weight'].shape[0]

    T = tensor_list(sd, d_model)
    lines, total = write_weights(f'{out}/weights.bin', T, d_model, n_classes)
    open(f'{out}/weights_manifest.txt', 'w').write('\n'.join(lines) + f'\nTONG: {total} so float32\n')

    X = np.load(f'{out}/test_x.npy'); Y = np.load(f'{out}/test_y.npy'); P = np.load(f'{out}/probs_python.npy')
    write_array(f'{out}/test_x.bin', X)
    write_array(f'{out}/test_y.bin', Y)
    write_array(f'{out}/probs_python.bin', P)

    print(f'Tác vụ: {exp} | d_model={d_model} | số lớp={n_classes}')
    print(f'weights.bin : {len(T)} tensor, {total:,} số float32, {os.path.getsize(out + "/weights.bin") / 1024:.1f} KB')
    print(f'test_x.bin  : {X.shape}, {os.path.getsize(out + "/test_x.bin") / 1e6:.1f} MB')
    print(f'test_y.bin  : {Y.shape} | probs_python.bin: {P.shape}')

    # Tự kiểm tra: đọc lại weights.bin, chạy 3 mẫu bằng numpy, so với xác suất Python đã lưu
    cfg, data = read_weights(f'{out}/weights.bin')
    worst = 0.0
    for i in range(3):
        p = np_forward(cfg, data, X[i])
        worst = max(worst, float(np.abs(p - P[i]).max()))
        print(f'  mẫu {i}: numpy-từ-.bin = {np.round(p, 4)} | Python = {np.round(P[i], 4)}')
    print(f'Lệch lớn nhất (3 mẫu): {worst:.2e} ->', 'OK, file .bin đúng thứ tự' if worst < 1e-4 else 'SAI, cần kiểm tra')
