// EmbeddingGemma 2 text-encoder kernels. Tokens of all sequences in a batch are packed
// back to back ([T, ...] row-major); per-token ops ignore sequence boundaries, attention and
// pooling use per-sequence offsets. Residual stream and all norms/softmax in fp32; GEMM operands
// (produced here) in bf16; GEMMs themselves run on cuBLASLt (fta-core gemm_lt) with fp32 accumulate.
#include "common.cuh"
#include <math.h>

#define EG_ATT_QT 8

FTA_D float eg_gelu_tanh(float x) {
    const float k0 = 0.7978845608028654f;  // sqrt(2/pi)
    return 0.5f * x * (1.f + tanhf(k0 * (x + 0.044715f * x * x * x)));
}

// block-wide sum, blockDim.x multiple of 32, <= 1024
FTA_D float eg_block_sum(float v, float* sh) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    int nw = (blockDim.x + 31) >> 5;
    float t = 0.f;
    for (int i = 0; i < nw; ++i) t += sh[i];
    return t;
}

// x[t,:] = table[ids[t],:] * scale ; xb = bf16(x)
__global__ void eg_embed_k(const int* ids, const __nv_bfloat16* table, int D, float scale, float* x, __nv_bfloat16* xb) {
    int t = blockIdx.x;
    const __nv_bfloat16* row = table + (size_t)ids[t] * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(row[d]) * scale;
        x[(size_t)t * D + d] = v;
        xb[(size_t)t * D + d] = __float2bfloat16_rn(v);
    }
}
FTA_EXPORT int eg_embed(const int* ids, int T, const void* table, int D, float scale, float* x, void* xb, void* st) {
    eg_embed_k<<<T, 128, 0, (cudaStream_t)st>>>(ids, (const __nv_bfloat16*)table, D, scale, x, (__nv_bfloat16*)xb);
    FTA_LAUNCH_RETURN();
}

// y = rmsnorm(prescale * in) * w ; out = (res + y) * postmul (res optional) ; outb = bf16(out)
// one block per row; out may alias res or in.
__global__ void eg_rmsnorm_k(const float* in, int D, const __nv_bfloat16* w, float eps, float prescale, const float* res, float postmul, float* out, __nv_bfloat16* outb) {
    __shared__ float sh[32];
    size_t r = blockIdx.x;
    const float* x = in + r * D;
    float ss = 0.f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = x[d] * prescale;
        ss += v * v;
    }
    float tot = eg_block_sum(ss, sh);
    float inv = powf(tot / (float)D + eps, -0.5f);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = x[d] * prescale * inv;
        if (w) v *= __bfloat162float(w[d]);
        if (res) v += res[r * D + d];
        v *= postmul;
        if (out) out[r * D + d] = v;
        if (outb) outb[r * D + d] = __float2bfloat16_rn(v);
    }
}
FTA_EXPORT int eg_rmsnorm(const float* in, int rows, int D, const void* w, float eps, float prescale, const float* res, float postmul, float* out, void* outb, void* st) {
    eg_rmsnorm_k<<<rows, 128, 0, (cudaStream_t)st>>>(in, D, (const __nv_bfloat16*)w, eps, prescale, res, postmul, out, (__nv_bfloat16*)outb);
    FTA_LAUNCH_RETURN();
}

// qkv f32 [T, (H + 2KV) * hd] -> q bf16 [T,H,hd], k/v bf16 [T,KV,hd]; q/k: rmsnorm(w) + rope; v: rmsnorm (no weight).
// grid (T, H + 2KV), block hd/2 threads (thread i owns dims i and i + hd/2).
__global__ void eg_qkv_prep_k(const float* qkv, const int* pos, int H, int KV, int hd, const __nv_bfloat16* qw, const __nv_bfloat16* kw, float eps, float theta, __nv_bfloat16* q, __nv_bfloat16* k, __nv_bfloat16* v) {
    __shared__ float sh[32];
    int t = blockIdx.x, slot = blockIdx.y, i = threadIdx.x, half = hd >> 1;
    const float* src = qkv + (size_t)t * (H + 2 * KV) * hd + (size_t)slot * hd;
    float a = src[i], b = src[i + half];
    float tot = eg_block_sum(a * a + b * b, sh);
    float inv = powf(tot / (float)hd + eps, -0.5f);
    a *= inv;
    b *= inv;
    __nv_bfloat16* dst;
    if (slot < H + KV) {
        const __nv_bfloat16* w = slot < H ? qw : kw;
        a *= __bfloat162float(w[i]);
        b *= __bfloat162float(w[i + half]);
        float invf = 1.0f / powf(theta, (float)(2 * i) / (float)hd);
        float f = (float)pos[t] * invf;
        float c = cosf(f), s = sinf(f);
        float ra = a * c - b * s, rb = b * c + a * s;
        a = ra;
        b = rb;
        dst = slot < H ? q + ((size_t)t * H + slot) * hd : k + ((size_t)t * KV + (slot - H)) * hd;
    } else {
        dst = v + ((size_t)t * KV + (slot - H - KV)) * hd;
    }
    dst[i] = __float2bfloat16_rn(a);
    dst[i + half] = __float2bfloat16_rn(b);
}
FTA_EXPORT int eg_qkv_prep(const float* qkv, const int* pos, int T, int H, int KV, int hd, const void* qw, const void* kw, float eps, float theta, void* q, void* k, void* v, void* st) {
    dim3 g(T, H + 2 * KV);
    eg_qkv_prep_k<<<g, hd / 2, 0, (cudaStream_t)st>>>(qkv, pos, H, KV, hd, (const __nv_bfloat16*)qw, (const __nv_bfloat16*)kw, eps, theta, (__nv_bfloat16*)q, (__nv_bfloat16*)k, (__nv_bfloat16*)v);
    FTA_LAUNCH_RETURN();
}

// Bidirectional attention, scale 1.0, optional window (|qi - kj| <= window; window < 0 = full).
// One block per (tile of up to 8 queries of one sequence, head). 128 threads.
// tiles: int4 {seq_start, seq_len, q0, unused}. smem: qs[QT][hd] + sc[QT][Lmax].
__global__ void eg_attn_k(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v, __nv_bfloat16* out, const int4* tiles, int H, int KV, int hd, int Lmax, int window) {
    extern __shared__ float smem[];
    float* qs = smem;
    float* sc = smem + EG_ATT_QT * hd;
    int4 tl = tiles[blockIdx.x];
    int s0 = tl.x, L = tl.y, q0 = tl.z;
    int nq = min(EG_ATT_QT, L - q0);
    int h = blockIdx.y, kvh = h / (H / KV);
    int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, nw = blockDim.x >> 5;
    for (int i = tid; i < EG_ATT_QT * hd; i += blockDim.x) {
        int qi = i / hd, d = i % hd;
        qs[i] = qi < nq ? __bfloat162float(q[((size_t)(s0 + q0 + qi) * H + h) * hd + d]) : 0.f;
    }
    __syncthreads();
    for (int j = w; j < L; j += nw) {
        float acc[EG_ATT_QT];
#pragma unroll
        for (int qi = 0; qi < EG_ATT_QT; ++qi) acc[qi] = 0.f;
        const __nv_bfloat16* kr = k + ((size_t)(s0 + j) * KV + kvh) * hd;
        for (int d = lane; d < hd; d += 32) {
            float kv = __bfloat162float(kr[d]);
#pragma unroll
            for (int qi = 0; qi < EG_ATT_QT; ++qi) acc[qi] += qs[qi * hd + d] * kv;
        }
#pragma unroll
        for (int qi = 0; qi < EG_ATT_QT; ++qi) {
            float a = acc[qi];
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
            if (lane == 0) {
                bool masked = window >= 0 && abs(q0 + qi - j) > window;
                sc[qi * Lmax + j] = masked ? -INFINITY : a;
            }
        }
    }
    __syncthreads();
    for (int qi = w; qi < nq; qi += nw) {
        float* row = sc + qi * Lmax;
        float m = -INFINITY;
        for (int j = lane; j < L; j += 32) m = fmaxf(m, row[j]);
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        float s = 0.f;
        for (int j = lane; j < L; j += 32) {
            float e = expf(row[j] - m);
            row[j] = e;
            s += e;
        }
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        float is = 1.f / s;
        for (int j = lane; j < L; j += 32) row[j] *= is;
    }
    __syncthreads();
    for (int d = tid; d < hd; d += blockDim.x) {
        float o[EG_ATT_QT];
#pragma unroll
        for (int qi = 0; qi < EG_ATT_QT; ++qi) o[qi] = 0.f;
        for (int j = 0; j < L; ++j) {
            float vv = __bfloat162float(v[((size_t)(s0 + j) * KV + kvh) * hd + d]);
#pragma unroll
            for (int qi = 0; qi < EG_ATT_QT; ++qi) o[qi] += sc[qi * Lmax + j] * vv;
        }
        for (int qi = 0; qi < nq; ++qi) out[((size_t)(s0 + q0 + qi) * H + h) * hd + d] = __float2bfloat16_rn(o[qi]);
    }
}
FTA_EXPORT int eg_attn(const void* q, const void* k, const void* v, void* out, const void* tiles, int ntiles, int H, int KV, int hd, int Lmax, int window, void* st) {
    size_t sm = (size_t)EG_ATT_QT * (hd + Lmax) * sizeof(float);
    if (sm > 48 * 1024) cudaFuncSetAttribute(eg_attn_k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    dim3 g(ntiles, H);
    eg_attn_k<<<g, 128, sm, (cudaStream_t)st>>>((const __nv_bfloat16*)q, (const __nv_bfloat16*)k, (const __nv_bfloat16*)v, (__nv_bfloat16*)out, (const int4*)tiles, H, KV, hd, Lmax, window);
    FTA_LAUNCH_RETURN();
}

// gu f32 [T, 2I] (gate | up) -> out bf16 [T, I] = gelu(gate) * up
__global__ void eg_geglu_k(const float* gu, int T, int I, __nv_bfloat16* out) {
    size_t n = (size_t)T * I;
    for (size_t e = blockIdx.x * (size_t)blockDim.x + threadIdx.x; e < n; e += (size_t)gridDim.x * blockDim.x) {
        size_t t = e / I, i = e % I;
        out[e] = __float2bfloat16_rn(eg_gelu_tanh(gu[t * 2 * I + i]) * gu[t * 2 * I + I + i]);
    }
}
FTA_EXPORT int eg_geglu(const float* gu, int T, int I, void* out, void* st) {
    eg_geglu_k<<<1024, 256, 0, (cudaStream_t)st>>>(gu, T, I, (__nv_bfloat16*)out);
    FTA_LAUNCH_RETURN();
}

// g f32 [T, P], ple f32 [T, NL, P] -> out bf16 [T, P] = gelu(g) * ple[:, layer, :]
__global__ void eg_ple_gate_k(const float* g, const float* ple, int T, int P, int NL, int layer, __nv_bfloat16* out) {
    size_t n = (size_t)T * P;
    for (size_t e = blockIdx.x * (size_t)blockDim.x + threadIdx.x; e < n; e += (size_t)gridDim.x * blockDim.x) {
        size_t t = e / P, i = e % P;
        out[e] = __float2bfloat16_rn(eg_gelu_tanh(g[e]) * ple[(t * NL + layer) * P + i]);
    }
}
FTA_EXPORT int eg_ple_gate(const float* g, const float* ple, int T, int P, int NL, int layer, void* out, void* st) {
    eg_ple_gate_k<<<1024, 256, 0, (cudaStream_t)st>>>(g, ple, T, P, NL, layer, (__nv_bfloat16*)out);
    FTA_LAUNCH_RETURN();
}

// y f32 [T, E]; seqs int2 {start, len} -> out f32 [B, E] = mean over the sequence's tokens
__global__ void eg_meanpool_k(const float* y, const int2* seqs, int E, float* out) {
    int2 s = seqs[blockIdx.x];
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        float acc = 0.f;
        for (int t = 0; t < s.y; ++t) acc += y[(size_t)(s.x + t) * E + e];
        out[(size_t)blockIdx.x * E + e] = acc / (float)s.y;
    }
}
FTA_EXPORT int eg_meanpool(const float* y, const void* seqs, int B, int E, float* out, void* st) {
    eg_meanpool_k<<<B, 256, 0, (cudaStream_t)st>>>(y, (const int2*)seqs, E, out);
    FTA_LAUNCH_RETURN();
}
