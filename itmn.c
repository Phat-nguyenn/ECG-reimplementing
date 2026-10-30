/*
 * itmn.c - Suy luận (inference) mô hình ITMN bằng C thuần.
 *
 * Đọc:   <thư_mục>/weights.bin   (trọng số, do export_c.py xuất ra)
 *        <thư_mục>/test_x.bin    (dữ liệu test đã lọc nhiễu, N x 1000 x 12)
 * Ghi:   <thư_mục>/probs_c.bin   (xác suất C dự đoán, N x số_lớp)
 * Nếu có <thư_mục>/probs_python.bin thì tự so sánh với Python.
 *
 * Biên dịch:   gcc -O2 -o itmn itmn.c -lm
 *   (chạy nhiều luồng: thêm -fopenmp)
 * Chạy:        ./itmn data/super            (toàn bộ tập test)
 *              ./itmn data/super 20         (chỉ 20 mẫu đầu, để thử nhanh)
 *
 * Quy ước bộ nhớ: mọi tensor 2 chiều (C kênh x L thời điểm) lưu thành MẢNG 1 CHIỀU,
 * phần tử (kênh c, thời điểm t) nằm ở vị trí c*L + t   (row-major).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define MAGIC 0x4E4D5449          /* 'ITMN' */
#define AT(buf, c, t, L) (buf)[(size_t)(c) * (L) + (t)]   /* truy cập (kênh c, thời điểm t) */

/* ===================================================================== */
/* 1. ĐỌC FILE                                                           */
/* ===================================================================== */

static void *read_file(const char *path, size_t *size)
{
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Khong mo duoc file: %s\n", path); exit(1); }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    void *buf = malloc((size_t)n);
    if (!buf || fread(buf, 1, (size_t)n, f) != (size_t)n) { fprintf(stderr, "Loi doc file: %s\n", path); exit(1); }
    fclose(f);
    *size = (size_t)n;
    return buf;
}

/* File mảng: [số chiều][kích thước từng chiều][dữ liệu float32] (do write_array trong export_c.py tạo) */
typedef struct { int ndim, shape[4]; float *data; void *raw; } Array;

static int load_array(const char *path, Array *a)
{
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    fclose(f);
    size_t size; a->raw = read_file(path, &size);
    int *h = (int *)a->raw;
    a->ndim = h[0];
    for (int i = 0; i < a->ndim; i++) a->shape[i] = h[1 + i];
    a->data = (float *)(h + 1 + a->ndim);
    return 1;
}

static void save_array(const char *path, const float *data, int rows, int cols)
{
    FILE *f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "Khong ghi duoc file: %s\n", path); exit(1); }
    int h[3] = {2, rows, cols};
    fwrite(h, sizeof(int), 3, f);
    fwrite(data, sizeof(float), (size_t)rows * cols, f);
    fclose(f);
}

/* ===================================================================== */
/* 2. TRỌNG SỐ: đọc lần lượt theo ĐÚNG thứ tự trong export_c.py          */
/* ===================================================================== */

typedef struct { float *W, *b, *scale, *shift; } ConvBN;            /* Conv1d k=1 + BatchNorm */

typedef struct {                                                      /* Nhánh Inception */
    float *Wb, *W1, *W2, *W3, *W4, *scale, *shift;
} IncepW;

typedef struct {                                                      /* Nhánh Mamba */
    int D, Di, R, N, K;               /* D: số kênh, Di = 2D, R: dt_rank, N: d_state, K: d_conv */
    float *rms, *Win, *Wc, *bc, *Wx, *Wdt, *bdt, *A, *Dv, *Wout;
} MambaW;

typedef struct { int cin, D; ConvBN proj; IncepW inc; MambaW mb; } BlockW;

typedef struct {
    int d_model, n_classes, in_ch, seq_len, d_state, d_conv;
    ConvBN enc;
    BlockW blk[5];
    float *Wcls, *bcls;
    void *raw;
} Model;

typedef struct { float *p, *end; } Reader;

static float *take(Reader *r, size_t n)   /* lấy n số tiếp theo trong dải số */
{
    float *out = r->p;
    r->p += n;
    if (r->p > r->end) { fprintf(stderr, "weights.bin bi thieu du lieu\n"); exit(1); }
    return out;
}

static void load_model(const char *path, Model *m)
{
    size_t size; m->raw = read_file(path, &size);
    int *h = (int *)m->raw;
    if (h[0] != MAGIC || h[1] != 1) { fprintf(stderr, "Sai dinh dang weights.bin\n"); exit(1); }
    m->d_model = h[2]; m->n_classes = h[3]; m->in_ch = h[4];
    m->seq_len = h[5]; m->d_state = h[6]; m->d_conv = h[7];

    int d = m->d_model, N = m->d_state, KC = m->d_conv;
    Reader r = { (float *)(h + 8), (float *)((char *)m->raw + size - 4) };

    m->enc.W = take(&r, (size_t)d * m->in_ch);  m->enc.b = take(&r, d);
    m->enc.scale = take(&r, d);                 m->enc.shift = take(&r, d);

    int cin[5] = {d, d, d, d, d}, cout[5] = {d, d, d, d, 2 * d};
    for (int i = 0; i < 5; i++) {
        BlockW *B = &m->blk[i];
        int D = cout[i], q = D / 4, Di = 2 * D, R = (D + 15) / 16;
        B->cin = cin[i]; B->D = D;
        B->proj.W = take(&r, (size_t)D * cin[i]); B->proj.b = take(&r, D);
        B->proj.scale = take(&r, D);              B->proj.shift = take(&r, D);

        B->inc.Wb = take(&r, (size_t)q * D);      B->inc.W1 = take(&r, (size_t)q * D);
        B->inc.W2 = take(&r, (size_t)q * q * 9);  B->inc.W3 = take(&r, (size_t)q * q * 19);
        B->inc.W4 = take(&r, (size_t)q * q * 39);
        B->inc.scale = take(&r, D);               B->inc.shift = take(&r, D);

        MambaW *M = &B->mb;
        M->D = D; M->Di = Di; M->R = R; M->N = N; M->K = KC;
        M->rms  = take(&r, D);
        M->Win  = take(&r, (size_t)2 * Di * D);
        M->Wc   = take(&r, (size_t)Di * KC);      M->bc  = take(&r, Di);
        M->Wx   = take(&r, (size_t)(R + 2 * N) * Di);
        M->Wdt  = take(&r, (size_t)Di * R);       M->bdt = take(&r, Di);
        M->A    = take(&r, (size_t)Di * N);       M->Dv  = take(&r, Di);
        M->Wout = take(&r, (size_t)D * Di);
    }
    m->Wcls = take(&r, (size_t)m->n_classes * 2 * d);
    m->bcls = take(&r, m->n_classes);

    if (r.p != r.end || *(int *)r.end != MAGIC) {   /* phải đọc vừa khít tới dấu kết thúc */
        fprintf(stderr, "Doc lech weights.bin: thu tu doc khong khop file\n"); exit(1);
    }
}

/* ===================================================================== */
/* 3. CÁC PHÉP TOÁN CƠ BẢN  (x: C kênh x L thời điểm, lưu c*L + t)       */
/* ===================================================================== */

static float silu(float x)     { return x / (1.0f + expf(-x)); }
static float softplus(float x) { return x > 20.0f ? x : log1pf(expf(x)); }   /* giống PyTorch */
static float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

/* Conv1d kernel=1 (cũng là phép Linear áp dụng ở mọi thời điểm):
   out[o][t] = b[o] + sum_c W[o][c] * x[c][t] */
static void conv1x1(const float *x, int Cin, int L, const float *W, const float *b, float *out, int Cout)
{
    for (int o = 0; o < Cout; o++) {
        float *y = &AT(out, o, 0, L);
        float bias = b ? b[o] : 0.0f;
        for (int t = 0; t < L; t++) y[t] = bias;
        for (int c = 0; c < Cin; c++) {
            float w = W[(size_t)o * Cin + c];
            const float *xc = &AT(x, c, 0, L);
            for (int t = 0; t < L; t++) y[t] += w * xc[t];
        }
    }
}

/* Conv1d kernel=K, padding "same" (K lẻ, đệm 0 hai đầu), không bias:
   out[o][t] = sum_c sum_k W[o][c][k] * x[c][t + k - pad] */
static void conv_same(const float *x, int Cin, int L, const float *W, int K, float *out, int Cout)
{
    int pad = (K - 1) / 2;
    memset(out, 0, sizeof(float) * (size_t)Cout * L);
    for (int o = 0; o < Cout; o++) {
        float *y = &AT(out, o, 0, L);
        for (int c = 0; c < Cin; c++) {
            const float *xc = &AT(x, c, 0, L);
            const float *w = &W[((size_t)o * Cin + c) * K];
            for (int k = 0; k < K; k++) {
                int s = k - pad;                              /* độ dời */
                int t0 = s < 0 ? -s : 0, t1 = s > 0 ? L - s : L;
                float wk = w[k];
                for (int t = t0; t < t1; t++) y[t] += wk * xc[t + s];
            }
        }
    }
}

/* BatchNorm (đã gộp sẵn): x = x * scale[c] + shift[c] */
static void bn_affine(float *x, int C, int L, const float *scale, const float *shift)
{
    for (int c = 0; c < C; c++) {
        float s = scale[c], h = shift[c];
        float *xc = &AT(x, c, 0, L);
        for (int t = 0; t < L; t++) xc[t] = xc[t] * s + h;
    }
}

static void relu(float *x, size_t n) { for (size_t i = 0; i < n; i++) if (x[i] < 0) x[i] = 0; }

/* MaxPool1d(kernel=3, stride=1, padding=1): giữ nguyên độ dài */
static void maxpool3(const float *x, int C, int L, float *out)
{
    for (int c = 0; c < C; c++) {
        const float *xc = &AT(x, c, 0, L);
        float *y = &AT(out, c, 0, L);
        for (int t = 0; t < L; t++) {
            float v = xc[t];
            if (t > 0 && xc[t - 1] > v) v = xc[t - 1];
            if (t < L - 1 && xc[t + 1] > v) v = xc[t + 1];
            y[t] = v;
        }
    }
}

/* MaxPool1d(kernel=2, stride=2): độ dài giảm một nửa */
static void maxpool2(const float *x, int C, int L, float *out)
{
    int L2 = L / 2;
    for (int c = 0; c < C; c++)
        for (int t = 0; t < L2; t++) {
            float a = AT(x, c, 2 * t, L), b = AT(x, c, 2 * t + 1, L);
            AT(out, c, t, L2) = a > b ? a : b;
        }
}

/* RMSNorm theo chiều kênh, tại mỗi thời điểm t:
   out[c][t] = x[c][t] / sqrt(mean_c(x^2) + 1e-5) * w[c] */
static void rmsnorm(const float *x, int C, int L, const float *w, float *out)
{
    for (int t = 0; t < L; t++) {
        float ms = 0.0f;
        for (int c = 0; c < C; c++) { float v = AT(x, c, t, L); ms += v * v; }
        float inv = 1.0f / sqrtf(ms / C + 1e-5f);
        for (int c = 0; c < C; c++) AT(out, c, t, L) = AT(x, c, t, L) * inv * w[c];
    }
}

/* ===================================================================== */
/* 4. KHỐI MAMBA (selective scan)                                         */
/* ===================================================================== */

typedef struct { float *a, *b, *c, *d, *e, *f; } Work;   /* vùng nhớ tạm, mỗi ô đủ 4*d_model*seq_len số */

/* u: đầu vào đã RMSNorm (D x L);  out: D x L */
static void mamba(const MambaW *M, const float *u, int L, float *out, Work *w)
{
    int D = M->D, Di = M->Di, R = M->R, N = M->N, K = M->K;
    float *xz  = w->a;                         /* (2*Di) x L : Di hàng đầu là x, Di hàng sau là z */
    float *xc  = w->b;                         /* Di x L : x sau conv nhân quả + SiLU */
    float *dbc = w->c;                         /* (R + 2N) x L : dt, B, C */
    float *dl  = w->d;                         /* Di x L : delta (bước thời gian) */
    float *y   = w->e;                         /* Di x L */
    float *h   = w->f;                         /* Di x N : bộ nhớ trạng thái */

    conv1x1(u, D, L, M->Win, NULL, xz, 2 * Di);              /* in_proj */
    const float *xs = xz, *z = xz + (size_t)Di * L;

    for (int j = 0; j < Di; j++)                             /* conv1d nhân quả: chỉ nhìn quá khứ */
        for (int t = 0; t < L; t++) {
            float s = M->bc[j];
            for (int k = 0; k < K; k++) {
                int tt = t - (K - 1) + k;
                if (tt >= 0) s += M->Wc[j * K + k] * AT(xs, j, tt, L);
            }
            AT(xc, j, t, L) = silu(s);
        }

    conv1x1(xc, Di, L, M->Wx, NULL, dbc, R + 2 * N);          /* x_proj -> dt, B, C */
    const float *dt = dbc, *Bm = dbc + (size_t)R * L, *Cm = dbc + (size_t)(R + N) * L;

    conv1x1(dt, R, L, M->Wdt, M->bdt, dl, Di);               /* dt_proj */
    for (size_t i = 0; i < (size_t)Di * L; i++) dl[i] = softplus(dl[i]);

    memset(h, 0, sizeof(float) * (size_t)Di * N);            /* bộ nhớ ban đầu = 0 */
    for (int t = 0; t < L; t++) {                            /* quét từ trái sang phải */
        for (int j = 0; j < Di; j++) {
            float d = AT(dl, j, t, L), xv = AT(xc, j, t, L), acc = 0.0f;
            float *hj = &h[(size_t)j * N];
            const float *Aj = &M->A[(size_t)j * N];
            for (int n = 0; n < N; n++) {
                hj[n] = expf(d * Aj[n]) * hj[n] + d * AT(Bm, n, t, L) * xv;   /* cập nhật bộ nhớ */
                acc += hj[n] * AT(Cm, n, t, L);                                /* đọc bộ nhớ */
            }
            AT(y, j, t, L) = (acc + xv * M->Dv[j]) * silu(AT(z, j, t, L));
        }
    }
    conv1x1(y, Di, L, M->Wout, NULL, out, D);                /* out_proj */
}

/* ===================================================================== */
/* 5. KHỐI ITM = Inception + Mamba                                       */
/* ===================================================================== */

typedef struct { float *h, *mp, *bot, *x1, *x2, *nrm; Work w; } Buffers;

/* x: cin x L  ->  out: D x L */
static void itm_block(const BlockW *B, const float *x, int L, float *out, Buffers *bf)
{
    int D = B->D, q = D / 4;
    size_t qL = (size_t)q * L;

    conv1x1(x, B->cin, L, B->proj.W, B->proj.b, bf->h, D);           /* chiếu kênh + BN */
    bn_affine(bf->h, D, L, B->proj.scale, B->proj.shift);

    /* Nhánh Inception: nối 4 nhánh con, mỗi nhánh q kênh */
    maxpool3(bf->h, D, L, bf->mp);
    conv1x1(bf->mp, D, L, B->inc.W1, NULL, bf->x1, q);                /* kênh 0..q-1   */
    conv1x1(bf->h, D, L, B->inc.Wb, NULL, bf->bot, q);                /* bottleneck    */
    conv_same(bf->bot, q, L, B->inc.W2, 9,  bf->x1 + 1 * qL, q);      /* kênh q..2q-1  */
    conv_same(bf->bot, q, L, B->inc.W3, 19, bf->x1 + 2 * qL, q);      /* kênh 2q..3q-1 */
    conv_same(bf->bot, q, L, B->inc.W4, 39, bf->x1 + 3 * qL, q);      /* kênh 3q..4q-1 */
    bn_affine(bf->x1, D, L, B->inc.scale, B->inc.shift);
    relu(bf->x1, (size_t)D * L);

    /* Nhánh Mamba */
    rmsnorm(bf->h, D, L, B->mb.rms, bf->nrm);
    mamba(&B->mb, bf->nrm, L, bf->x2, &bf->w);
    relu(bf->x2, (size_t)D * L);

    for (size_t i = 0; i < (size_t)D * L; i++) out[i] = bf->x1[i] + bf->x2[i];   /* cộng 2 nhánh */
}

/* ===================================================================== */
/* 6. TOÀN BỘ MÔ HÌNH                                                    */
/* ===================================================================== */

static Buffers alloc_buffers(const Model *m, float **act0, float **act1)
{
    size_t big = (size_t)4 * m->d_model * m->seq_len;      /* đủ cho tensor lớn nhất */
    Buffers bf;
    float **all[] = {&bf.h, &bf.mp, &bf.bot, &bf.x1, &bf.x2, &bf.nrm,
                     &bf.w.a, &bf.w.b, &bf.w.c, &bf.w.d, &bf.w.e, &bf.w.f, act0, act1};
    for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); i++) {
        *all[i] = (float *)malloc(sizeof(float) * big);
        if (!*all[i]) { fprintf(stderr, "Khong du bo nho\n"); exit(1); }
    }
    return bf;
}

static void free_buffers(Buffers *bf, float *a0, float *a1)
{
    float *all[] = {bf->h, bf->mp, bf->bot, bf->x1, bf->x2, bf->nrm,
                    bf->w.a, bf->w.b, bf->w.c, bf->w.d, bf->w.e, bf->w.f, a0, a1};
    for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); i++) free(all[i]);
}

/* sample: L x 12 (đúng như trong test_x.bin)  ->  probs: n_classes xác suất */
static void forward(const Model *m, const float *sample, float *probs, Buffers *bf, float *a, float *b)
{
    int L = m->seq_len, d = m->d_model, C = m->in_ch;

    for (int c = 0; c < C; c++)                       /* xoay (L x 12) thành (12 x L) */
        for (int t = 0; t < L; t++) AT(b, c, t, L) = sample[(size_t)t * C + c];

    conv1x1(b, C, L, m->enc.W, m->enc.b, a, d);       /* encoder */
    bn_affine(a, d, L, m->enc.scale, m->enc.shift);

    /* ITM -> ITM -> MaxPool -> ITM -> ITM -> MaxPool -> ITM ; a và b luân phiên làm đầu vào/đầu ra */
    itm_block(&m->blk[0], a, L, b, bf);
    itm_block(&m->blk[1], b, L, a, bf);
    maxpool2(a, d, L, b); L /= 2;
    itm_block(&m->blk[2], b, L, a, bf);
    itm_block(&m->blk[3], a, L, b, bf);
    maxpool2(b, d, L, a); L /= 2;
    itm_block(&m->blk[4], a, L, b, bf);                /* b: (2d) x L */

    int F = 2 * d;
    for (int k = 0; k < m->n_classes; k++) {           /* trung bình theo thời gian -> Linear -> sigmoid */
        float s = m->bcls[k];
        for (int c = 0; c < F; c++) {
            float mean = 0.0f;
            for (int t = 0; t < L; t++) mean += AT(b, c, t, L);
            s += m->Wcls[(size_t)k * F + c] * (mean / L);
        }
        probs[k] = sigmoidf(s);
    }
}

static double now_seconds(void)
{
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

/* ===================================================================== */
/* 7. CHƯƠNG TRÌNH CHÍNH                                                 */
/* ===================================================================== */

int main(int argc, char **argv)
{
    if (argc < 2) { printf("Cach dung: itmn <thu_muc_du_lieu> [so_mau]\nVi du:     itmn data/super\n"); return 1; }
    const char *dir = argv[1];
    char path[1024];

    Model m;
    snprintf(path, sizeof path, "%s/weights.bin", dir);
    load_model(path, &m);

    Array X;
    snprintf(path, sizeof path, "%s/test_x.bin", dir);
    if (!load_array(path, &X)) { fprintf(stderr, "Khong mo duoc %s\n", path); return 1; }
    int N = X.shape[0], L = X.shape[1], C = X.shape[2];
    if (L != m.seq_len || C != m.in_ch) { fprintf(stderr, "Kich thuoc test_x khong khop mo hinh\n"); return 1; }
    if (argc >= 3 && atoi(argv[2]) > 0 && atoi(argv[2]) < N) N = atoi(argv[2]);

    int K = m.n_classes;
    float *P = (float *)malloc(sizeof(float) * (size_t)N * K);
    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif
    printf("Mo hinh  : d_model=%d, so lop=%d\n", m.d_model, K);
    printf("Du lieu  : %d mau x %d thoi diem x %d dao trinh | so luong CPU: %d\n", N, L, C, threads);

    double t0 = now_seconds();
#ifdef _OPENMP
    #pragma omp parallel
#endif
    {
        float *a, *b;
        Buffers bf = alloc_buffers(&m, &a, &b);         /* mỗi luồng một vùng nhớ tạm riêng */
#ifdef _OPENMP
        #pragma omp for schedule(dynamic)
#endif
        for (int i = 0; i < N; i++)
            forward(&m, X.data + (size_t)i * L * C, P + (size_t)i * K, &bf, a, b);
        free_buffers(&bf, a, b);
    }
    double sec = now_seconds() - t0;
    printf("Thoi gian: %.2f s tong | %.2f ms / mau\n", sec, 1000.0 * sec / N);

    snprintf(path, sizeof path, "%s/probs_c.bin", dir);
    save_array(path, P, N, K);
    printf("Da ghi   : %s\n", path);

    Array Pp;                                            /* tự so sánh với Python nếu có */
    snprintf(path, sizeof path, "%s/probs_python.bin", dir);
    if (load_array(path, &Pp)) {
        double maxd = 0, sumd = 0; long same = 0, total = (long)N * K;
        for (long i = 0; i < total; i++) {
            double dd = fabs((double)P[i] - Pp.data[i]);
            if (dd > maxd) maxd = dd;
            sumd += dd;
            same += ((P[i] >= 0.5f) == (Pp.data[i] >= 0.5f));
        }
        printf("\nSo voi Python (%d mau dau):\n", N);
        printf("  Lech xac suat lon nhat : %.3e\n", maxd);
        printf("  Lech xac suat trung binh: %.3e\n", sumd / total);
        printf("  Du doan (nguong 0.5) giong nhau: %.4f%%\n", 100.0 * same / total);
        printf("  Mau 0  C     :"); for (int k = 0; k < K && k < 6; k++) printf(" %.4f", P[k]);      printf("\n");
        printf("  Mau 0  Python:"); for (int k = 0; k < K && k < 6; k++) printf(" %.4f", Pp.data[k]); printf("\n");
        free(Pp.raw);
    }
    free(P); free(X.raw); free(m.raw);
    return 0;
}
