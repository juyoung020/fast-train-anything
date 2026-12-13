#include "common.cuh"
#include "reduce.cuh"

struct FtaAdamHyper {
    float lr, beta1, beta2, eps, wd;
    float max_norm;
    float grad_scale;
    float last_norm;
    unsigned long long step;
    unsigned long long anneal;
    unsigned int skip_nonfinite;
    unsigned int skipped;
    unsigned int bar_count, bar_gen;
};

FTA_D void grid_barrier(FtaAdamHyper* h) {
    __syncthreads();
    if (threadIdx.x == 0) {
        volatile unsigned int* gen = &h->bar_gen;
        unsigned int g = *gen;
        __threadfence();
        if (atomicAdd(&h->bar_count, 1u) == gridDim.x - 1) {
            h->bar_count = 0;
            __threadfence();
            atomicAdd(&h->bar_gen, 1u);
        } else {
            while (*gen == g) __nanosleep(64);
        }
        __threadfence();
    }
    __syncthreads();
}

__global__ void __launch_bounds__(256) k_adamw(float* p, float* g, float* m, float* v, __nv_bfloat16* pq, size_t n, FtaAdamHyper* h, float* partials,
                                               FtaStepCtl* ctl) {
    __shared__ float sm[32];
    size_t nth = (size_t)gridDim.x * blockDim.x, tid = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    size_t n4 = n / 4;
    const float4* g4 = reinterpret_cast<const float4*>(g);
    float gs = h->grad_scale;
    unsigned long long step = h->step;

    float a[4] = {0.f, 0.f, 0.f, 0.f};
    for (size_t i = tid; i < n4; i += nth) {
        float4 q = g4[i];
        q.x *= gs; q.y *= gs; q.z *= gs; q.w *= gs;
        a[0] = __fadd_rn(a[0], __fmul_rn(q.x, q.x)); a[1] = __fadd_rn(a[1], __fmul_rn(q.y, q.y));
        a[2] = __fadd_rn(a[2], __fmul_rn(q.z, q.z)); a[3] = __fadd_rn(a[3], __fmul_rn(q.w, q.w));
    }
    for (size_t i = n4 * 4 + tid; i < n; i += nth) { float q = g[i] * gs; a[0] = __fadd_rn(a[0], __fmul_rn(q, q)); }
    float bs = block_reduce<256>(__fadd_rn(__fadd_rn(a[0], a[1]), __fadd_rn(a[2], a[3])), sm);
    if (threadIdx.x == 0) partials[blockIdx.x] = bs;
    grid_barrier(h);

    float tot = 0.f;
    if (threadIdx.x == 0) { for (unsigned b = 0; b < gridDim.x; ++b) tot = __fadd_rn(tot, partials[b]); sm[0] = tot; }
    __syncthreads();
    tot = sm[0];
    float norm = sqrtf(tot);
    bool finite = isfinite(norm);
    float clip = (h->max_norm > 0.f && norm > h->max_norm) ? h->max_norm / (norm + 1e-6f) : 1.f;
    bool skip = !finite && h->skip_nonfinite;
    float lr = h->lr;
    if (h->anneal) lr = lr * fmaxf(0.f, 1.f - (float)step / (float)h->anneal);
    float b1 = h->beta1, b2 = h->beta2, eps = h->eps;
    float t = (float)(step + 1);
    float bc1 = 1.f - powf(b1, t), bc2 = 1.f - powf(b2, t);
    float step_size = lr / bc1, ibc2s = 1.f / sqrtf(bc2), decay = 1.f - lr * h->wd;
    float gsc = gs * clip;
    grid_barrier(h);
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        h->last_norm = norm;
        if (skip) { h->skipped += 1; if (ctl) ctl->nonfinite = 1; }
        else h->step = step + 1;
    }
    if (skip) {
        for (size_t i = tid; i < n; i += nth) g[i] = 0.f;
        return;
    }
    for (size_t i = tid; i < n; i += nth) {
        float gi = g[i] * gsc;
        float mi = b1 * m[i] + (1.f - b1) * gi;
        float vi = b2 * v[i] + (1.f - b2) * gi * gi;
        float pi = p[i] * decay - step_size * mi / (sqrtf(vi) * ibc2s + eps);
        p[i] = pi; m[i] = mi; v[i] = vi; g[i] = 0.f;
        if (pq) pq[i] = __float2bfloat16_rn(pi);
    }
}

FTA_EXPORT int fta_adamw_grid(int sms) {
    int per = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, k_adamw, 256, 0);
    if (per < 1) per = 1;
    return sms * per;
}
FTA_EXPORT int fta_adamw(float* p, float* g, float* m, float* v, void* pq, size_t n, void* hyper, float* partials, int grid, void* ctl, void* st) {
    if (!n) return 0;
    int need = fta_cdiv(n, 256 * 4);
    if (grid > need) grid = need;
    if (grid < 1) grid = 1;
    k_adamw<<<grid, 256, 0, (cudaStream_t)st>>>(p, g, m, v, (__nv_bfloat16*)pq, n, (FtaAdamHyper*)hyper, partials, (FtaStepCtl*)ctl);
    FTA_LAUNCH_RETURN();
}

__global__ void k_to_bf16(const float* x, __nv_bfloat16* y, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) y[i] = __float2bfloat16_rn(x[i]);
}
FTA_EXPORT int fta_to_bf16(const float* x, void* y, size_t n, void* st) {
    if (!n) return 0;
    int g = fta_cdiv(n, 256); if (g > 4096) g = 4096;
    k_to_bf16<<<g, 256, 0, (cudaStream_t)st>>>(x, (__nv_bfloat16*)y, n);
    FTA_LAUNCH_RETURN();
}

__global__ void k_muon_pre(const float* g, float* buf, __nv_bfloat16* X, int rows, int cols, float mu, int nesterov, const float* sumsq, int trans, int phase) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * cols) return;
    int r = i / cols, c = i % cols;
    if (phase == 0) {
        buf[i] = mu * buf[i] + g[i];
        return;
    }
    float u = nesterov ? g[i] + mu * buf[i] : buf[i];
    float inv = 1.f / (sqrtf(*sumsq) + 1e-7f);
    __nv_bfloat16 q = __float2bfloat16_rn(u * inv);
    if (trans) X[(size_t)c * rows + r] = q; else X[i] = q;
}

__global__ void k_muon_u(const float* g, const float* buf, float* u, int n, float mu, int nesterov) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) u[i] = nesterov ? g[i] + mu * buf[i] : buf[i];
}

__global__ void k_muon_post(float* p, float* g, const __nv_bfloat16* O, int rows, int cols, float lr, float wd, float scale, int trans, __nv_bfloat16* pq) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * cols) return;
    int r = i / cols, c = i % cols;
    float o = __bfloat162float(trans ? O[(size_t)c * rows + r] : O[i]);
    float pi = p[i] * (1.f - lr * wd) - lr * scale * o;
    p[i] = pi;
    g[i] = 0.f;
    if (pq) pq[i] = __float2bfloat16_rn(pi);
}
FTA_EXPORT int fta_muon_momentum(const float* g, float* buf, float* u, int rows, int cols, float mu, int nesterov, void* st) {
    int n = rows * cols;
    cudaStream_t s = (cudaStream_t)st;
    k_muon_pre<<<fta_cdiv(n, 256), 256, 0, s>>>(g, buf, nullptr, rows, cols, mu, nesterov, nullptr, 0, 0);
    k_muon_u<<<fta_cdiv(n, 256), 256, 0, s>>>(g, buf, u, n, mu, nesterov);
    FTA_LAUNCH_RETURN();
}
FTA_EXPORT int fta_muon_stage(const float* g, const float* buf, void* X, int rows, int cols, float mu, int nesterov, const float* sumsq, int trans, void* st) {
    int n = rows * cols;
    k_muon_pre<<<fta_cdiv(n, 256), 256, 0, (cudaStream_t)st>>>(g, (float*)buf, (__nv_bfloat16*)X, rows, cols, mu, nesterov, sumsq, trans, 1);
    FTA_LAUNCH_RETURN();
}
FTA_EXPORT int fta_muon_post(float* p, float* g, const void* O, int rows, int cols, float lr, float wd, float scale, int trans, void* pq, void* st) {
    int n = rows * cols;
    k_muon_post<<<fta_cdiv(n, 256), 256, 0, (cudaStream_t)st>>>(p, g, (const __nv_bfloat16*)O, rows, cols, lr, wd, scale, trans, (__nv_bfloat16*)pq);
    FTA_LAUNCH_RETURN();
}
