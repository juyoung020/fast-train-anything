// A2 launchers: tile copy/transpose, reductions, scans, philox, indexed copy (injected rng/replay).
#include "tile.cuh"
#include "reduce.cuh"
#include "scan.cuh"
#include "philox.cuh"

// ---------------- tile ----------------
// Any-alignment copy. dst is brought to 16 B alignment with a short predicated head; the body
// issues 128-bit stores, and 128-bit loads either directly (same misalignment) or from two aligned
// source vectors with a word shift (same 4-byte phase). Other phases use byte copies.
template <int P>
__global__ void k_copy(uint8_t* dst, const uint8_t* src, size_t n) {
    size_t head = (16 - ((uintptr_t)dst & 15)) & 15;
    if (head > n) head = n;
    size_t tid = blockIdx.x * (size_t)blockDim.x + threadIdx.x, nth = (size_t)gridDim.x * blockDim.x;
    if (tid < head) dst[tid] = src[tid];
    uint8_t* d = dst + head;
    const uint8_t* s = src + head;
    size_t body = (n - head) / 16, tail0 = head + body * 16;
    size_t sp = (uintptr_t)s & 15;
    if (sp == 0) {
        for (size_t i = tid; i < body; i += nth) fta_st128<P>(d + i * 16, fta_ld128<P>(s + i * 16));
    } else if ((sp & 3) == 0) {
        int k = (int)(sp >> 2);
        const uint4* sa = reinterpret_cast<const uint4*>(s - sp);
        for (size_t i = tid; i < body; i += nth) {
            uint4 v0 = fta_ld128<P>(sa + i), v1 = fta_ld128<P>(sa + i + 1);
            uint32_t w[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
            uint4 o;
            o.x = w[k]; o.y = w[k + 1]; o.z = w[k + 2]; o.w = w[k + 3];
            fta_st128<P>(d + i * 16, o);
        }
    } else {
        for (size_t i = tid; i < body * 16; i += nth) d[i] = s[i];
    }
    for (size_t i = tail0 + tid; i < n; i += nth) dst[i] = src[i];
}
FTA_EXPORT int fta_copy(void* dst, const void* src, size_t n, int policy, int sms, void* st) {
    if (!n) return 0;
    int g = fta_cdiv(n / 16 + 1, 256);
    int cap = sms * 8;
    if (g > cap) g = cap;
    cudaStream_t s = (cudaStream_t)st;
    switch (policy) {
        case FTA_CP_CS: k_copy<FTA_CP_CS><<<g, 256, 0, s>>>((uint8_t*)dst, (const uint8_t*)src, n); break;
        case FTA_CP_NA: k_copy<FTA_CP_NA><<<g, 256, 0, s>>>((uint8_t*)dst, (const uint8_t*)src, n); break;
        case FTA_CP_EF: k_copy<FTA_CP_EF><<<g, 256, 0, s>>>((uint8_t*)dst, (const uint8_t*)src, n); break;
        default: k_copy<FTA_CP_DEFAULT><<<g, 256, 0, s>>>((uint8_t*)dst, (const uint8_t*)src, n); break;
    }
    FTA_LAUNCH_RETURN();
}

// Transpose [rows][cols] -> [cols][rows] through a 32x32 swizzled smem tile: global reads and
// writes coalesced, column reads from smem bank-conflict free.
__global__ void k_transpose(float* out, const float* in, int rows, int cols) {
    __shared__ __align__(16) uint8_t sm[32 * 128];
    int bx = blockIdx.x * 32, by = blockIdx.y * 32;
    for (int r = threadIdx.y; r < 32; r += blockDim.y) {
        int gr = by + r, gc = bx + threadIdx.x;
        float v = (gr < rows && gc < cols) ? in[(size_t)gr * cols + gc] : 0.f;
        *reinterpret_cast<float*>(sm + swz_offset<128>(r, threadIdx.x * 4)) = v;
    }
    __syncthreads();
    for (int r = threadIdx.y; r < 32; r += blockDim.y) {
        int orow = bx + r, ocol = by + threadIdx.x;
        if (orow < cols && ocol < rows) out[(size_t)orow * rows + ocol] = *reinterpret_cast<float*>(sm + swz_offset<128>(threadIdx.x, r * 4));
    }
}
FTA_EXPORT int fta_transpose_f32(float* out, const float* in, int rows, int cols, void* st) {
    dim3 g(fta_cdiv(cols, 32), fta_cdiv(rows, 32)), b(32, 8);
    k_transpose<<<g, b, 0, (cudaStream_t)st>>>(out, in, rows, cols);
    FTA_LAUNCH_RETURN();
}

// ---------------- reduce ----------------
__global__ void __launch_bounds__(FTA_RED_BLOCK) k_reduce1(int op, const float* x, const float* y, size_t n, float* partials, float* out, int det) {
    __shared__ float sm[32];
    float v = fta_thread_chunk(op, x, y, n, (size_t)blockIdx.x * FTA_RED_CHUNK);
    v = block_reduce<FTA_RED_BLOCK>(v, sm, op);
    if (threadIdx.x == 0) {
        if (det) partials[blockIdx.x] = v;
        else if (op == FTA_ABSMAX) atomicMax(reinterpret_cast<int*>(out), __float_as_int(v));  // v >= 0
        else atomicAdd(out, v);  // one atomic per block (warp-shuffle-reduce-then-atomic)
    }
}
// single block, fixed sequential order over chunks of the partials
__global__ void __launch_bounds__(FTA_RED_BLOCK) k_reduce2(int op, const float* p, size_t g, float* out) {
    __shared__ float sm[32];
    int op2 = op == FTA_ABSMAX ? FTA_ABSMAX : FTA_SUM;
    float tot = 0.f;
    for (size_t base = 0; base < g; base += FTA_RED_CHUNK) {
        float v = fta_thread_chunk(op2 == FTA_ABSMAX ? FTA_SUM : FTA_SUM, p, nullptr, g, base);
        if (op2 == FTA_ABSMAX) {
            // chunk max (terms are already >= 0, combine with max)
            float a[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int k = 0; k < FTA_RED_ITEMS; ++k) {
                size_t i = base + threadIdx.x + (size_t)k * FTA_RED_BLOCK;
                a[k & 3] = fmaxf(a[k & 3], i < g ? p[i] : 0.f);
            }
            v = fmaxf(fmaxf(a[0], a[1]), fmaxf(a[2], a[3]));
        }
        v = block_reduce<FTA_RED_BLOCK>(v, sm, op2);
        tot = fta_combine(op2, tot, v);
    }
    if (threadIdx.x == 0) *out = tot;
}
FTA_EXPORT int fta_reduce(int op, const float* x, const float* y, size_t n, float* out, float* partials, int det, void* st) {
    cudaStream_t s = (cudaStream_t)st;
    int g = fta_cdiv(n ? n : 1, FTA_RED_CHUNK);
    if (!det) cudaMemsetAsync(out, 0, 4, s);
    k_reduce1<<<g, FTA_RED_BLOCK, 0, s>>>(op, x, y, n, partials, out, det);
    if (det) k_reduce2<<<1, FTA_RED_BLOCK, 0, s>>>(op, partials, g, out);
    FTA_LAUNCH_RETURN();
}

// One block per row (persistent-reduction, batch-invariant): out[r] = op over x[r*cols .. +cols].
__global__ void __launch_bounds__(FTA_RED_BLOCK) k_reduce_rows(int op, const float* x, const float* y, size_t cols, float* out) {
    __shared__ float sm[32];
    const float* xr = x + blockIdx.x * cols;
    const float* yr = y ? y + blockIdx.x * cols : nullptr;
    float tot = 0.f;
    for (size_t base = 0; base < cols; base += FTA_RED_CHUNK) {
        float v = fta_thread_chunk(op, xr, yr, cols, base);
        v = block_reduce<FTA_RED_BLOCK>(v, sm, op);
        tot = fta_combine(op, tot, v);
    }
    if (threadIdx.x == 0) out[blockIdx.x] = tot;
}
FTA_EXPORT int fta_reduce_rows(int op, const float* x, const float* y, size_t rows, size_t cols, float* out, void* st) {
    if (!rows) return 0;
    k_reduce_rows<<<(unsigned)rows, FTA_RED_BLOCK, 0, (cudaStream_t)st>>>(op, x, y, cols, out);
    FTA_LAUNCH_RETURN();
}

// Moments (count, mean, M2) with Chan's parallel merge (running-stats-delta-merge). Stage 1: each
// block reduces its chunk; stage 2: thread 0 merges block results in block order (deterministic).
struct FtaMom { float n, mean, m2; };
FTA_D FtaMom mom_merge(FtaMom a, FtaMom b) {
    if (b.n == 0.f) return a;
    if (a.n == 0.f) return b;
    float n = a.n + b.n, d = b.mean - a.mean;
    float mean = a.mean + d * (b.n / n);
    float m2 = a.m2 + b.m2 + d * d * (a.n * b.n / n);
    return {n, mean, m2};
}
FTA_D FtaMom mom_shfl(FtaMom m, int o) {
    return {__shfl_xor_sync(0xffffffffu, m.n, o), __shfl_xor_sync(0xffffffffu, m.mean, o), __shfl_xor_sync(0xffffffffu, m.m2, o)};
}
__global__ void __launch_bounds__(FTA_RED_BLOCK) k_moments1(const float* x, size_t n, FtaMom* part) {
    __shared__ FtaMom sm[32];
    FtaMom m = {0.f, 0.f, 0.f};
    size_t base = (size_t)blockIdx.x * FTA_RED_CHUNK;
    for (int k = 0; k < FTA_RED_ITEMS; ++k) {
        size_t i = base + threadIdx.x + (size_t)k * FTA_RED_BLOCK;
        if (i < n) m = mom_merge(m, FtaMom{1.f, x[i], 0.f});
    }
    for (int o = 1; o < 32; o <<= 1) {
        FtaMom q = mom_shfl(m, o);
        m = (threadIdx.x & o) ? mom_merge(q, m) : mom_merge(m, q);
    }
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = m;
    __syncthreads();
    if (threadIdx.x == 0) {
        FtaMom r = sm[0];
        for (int w = 1; w < FTA_RED_BLOCK / 32; ++w) r = mom_merge(r, sm[w]);
        part[blockIdx.x] = r;
    }
}
__global__ void k_moments2(const FtaMom* part, int g, float* out) {
    FtaMom r = part[0];
    for (int i = 1; i < g; ++i) r = mom_merge(r, part[i]);
    out[0] = r.n; out[1] = r.mean; out[2] = r.m2;
}
FTA_EXPORT int fta_moments(const float* x, size_t n, float* out3, float* partials, void* st) {
    cudaStream_t s = (cudaStream_t)st;
    int g = fta_cdiv(n ? n : 1, FTA_RED_CHUNK);
    k_moments1<<<g, FTA_RED_BLOCK, 0, s>>>(x, n, (FtaMom*)partials);
    k_moments2<<<1, 1, 0, s>>>((const FtaMom*)partials, g, out3);
    FTA_LAUNCH_RETURN();
}

// ---------------- scan ----------------
__global__ void k_scan_seq(const float* x, const float* a, const float* init, float* y, int T, int B) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= B) return;
    scan_discounted_row<4>(x, a, y, T, B, e, init ? init[e] : 0.f);
}
// Chunked parallel scan, one block per env (chunkwise-parallel-recurrence / chunk-carry-prefix):
// each thread composes its chunk into an affine map, the block does a log-depth suffix scan of
// the maps in smem (associative-scan-linear-recurrence), then each thread replays its chunk with
// its carry. Only the 256 carries live in smem; no intermediate HBM writes.
__global__ void __launch_bounds__(256) k_scan_chunked(const float* x, const float* a, const float* init, float* y, int T, int B) {
    __shared__ float sa[256], sb[256];
    int e = blockIdx.x, j = threadIdx.x;
    int L = (T + 255) / 256;
    int t0 = j * L, t1 = min(T, t0 + L);
    FtaAff f = {1.f, 0.f};
    for (int t = t1 - 1; t >= t0; --t) {
        float at = a[(size_t)t * B + e], xt = x[(size_t)t * B + e];
        f = {__fmul_rn(at, f.a), __fadd_rn(xt, __fmul_rn(at, f.b))};
    }
    sa[j] = f.a; sb[j] = f.b;
    __syncthreads();
    // inclusive suffix scan: F_j = f_j o f_{j+1} o ... o f_255
    for (int o = 1; o < 256; o <<= 1) {
        float na = sa[j], nb = sb[j];
        if (j + o < 256) {
            float ga = sa[j + o], gb = sb[j + o];
            nb = __fadd_rn(__fmul_rn(na, gb), nb);
            na = __fmul_rn(na, ga);
        }
        __syncthreads();
        sa[j] = na; sb[j] = nb;
        __syncthreads();
    }
    float c0 = init ? init[e] : 0.f;
    float c = j + 1 < 256 ? __fadd_rn(__fmul_rn(sa[j + 1], c0), sb[j + 1]) : c0;
    for (int t = t1 - 1; t >= t0; --t) {
        c = __fadd_rn(x[(size_t)t * B + e], __fmul_rn(a[(size_t)t * B + e], c));
        y[(size_t)t * B + e] = c;
    }
}
FTA_EXPORT int fta_scan_discounted(const float* x, const float* a, const float* init, float* y, int T, int B, int chunked, void* st) {
    cudaStream_t s = (cudaStream_t)st;
    if (chunked) k_scan_chunked<<<B, 256, 0, s>>>(x, a, init, y, T, B);
    else k_scan_seq<<<fta_cdiv(B, 128), 128, 0, s>>>(x, a, init, y, T, B);
    FTA_LAUNCH_RETURN();
}

// ---------------- philox ----------------
// out[env*k + i], i < k: uniform [0,1) (dist 0) or standard normal (dist 1, Box-Muller pairs).
// step = *step_ptr + step_add when step_ptr != null (graph replay reads the device counter).
__global__ void k_philox(float* out, int n_env, int k, uint2 key, uint32_t site, const unsigned long long* step_ptr, unsigned long long step_add, int dist) {
    int nb = (k + 3) / 4;
    long long id = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (id >= (long long)n_env * nb) return;
    int env = (int)(id / nb), b = (int)(id % nb);
    uint32_t step = (uint32_t)((step_ptr ? *step_ptr : 0ull) + step_add);
    uint4 r = philox4x32(make_uint4((uint32_t)env, (uint32_t)b, step, site), key);
    float v[4];
    if (dist == 0) {
        v[0] = fta_u01(r.x); v[1] = fta_u01(r.y); v[2] = fta_u01(r.z); v[3] = fta_u01(r.w);
    } else {
        float r0 = sqrtf(-2.f * logf(fta_u01_open0(r.x))), r1 = sqrtf(-2.f * logf(fta_u01_open0(r.z)));
        float t0 = 6.283185307179586f * fta_u01(r.y), t1 = 6.283185307179586f * fta_u01(r.w);
        v[0] = r0 * cosf(t0); v[1] = r0 * sinf(t0); v[2] = r1 * cosf(t1); v[3] = r1 * sinf(t1);
    }
    float* o = out + (size_t)env * k + b * 4;
#pragma unroll
    for (int q = 0; q < 4; ++q)
        if (b * 4 + q < k) o[q] = v[q];
}
FTA_EXPORT int fta_philox(float* out, int n_env, int k, uint64_t seed, uint32_t site, const unsigned long long* step_ptr, unsigned long long step_add, int dist, void* st) {
    long long n = (long long)n_env * ((k + 3) / 4);
    if (!n) return 0;
    uint2 key = make_uint2((uint32_t)seed, (uint32_t)(seed >> 32));
    k_philox<<<fta_cdiv(n, 256), 256, 0, (cudaStream_t)st>>>(out, n_env, k, key, site, step_ptr, step_add, dist);
    FTA_LAUNCH_RETURN();
}
FTA_EXPORT void fta_philox_host(const uint32_t* ctr, const uint32_t* key, uint32_t* out) {
    uint4 r = philox4x32(make_uint4(ctr[0], ctr[1], ctr[2], ctr[3]), make_uint2(key[0], key[1]));
    out[0] = r.x; out[1] = r.y; out[2] = r.z; out[3] = r.w;
}

// ---------------- indexed copy (injected rng, module replay) ----------------
// dst[0..n) = table[rec*n ..] with rec = min(*step_ptr + step_add, nrec-1): a recorded sequence
// indexed by the device step counter, so the copy is a fixed graph node yet serves record k at
// replay k.
__global__ void k_copy_indexed(uint32_t* dst, const uint32_t* table, size_t nw, unsigned long long nrec, const unsigned long long* step_ptr, unsigned long long step_mul, unsigned long long step_add) {
    unsigned long long rec = (step_ptr ? *step_ptr : 0ull) * step_mul + step_add;
    if (rec >= nrec) rec = nrec - 1;
    const uint32_t* src = table + rec * nw;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < nw; i += (size_t)gridDim.x * blockDim.x) dst[i] = src[i];
}
FTA_EXPORT int fta_copy_indexed(void* dst, const void* table, size_t nbytes, unsigned long long nrec, const unsigned long long* step_ptr, unsigned long long step_mul, unsigned long long step_add, void* st) {
    size_t nw = nbytes / 4;
    if (!nw || !nrec) return 0;
    int g = fta_cdiv(nw, 256); if (g > 2048) g = 2048;
    k_copy_indexed<<<g, 256, 0, (cudaStream_t)st>>>((uint32_t*)dst, (const uint32_t*)table, nw, nrec, step_ptr, step_mul, step_add);
    FTA_LAUNCH_RETURN();
}

// ---------------- compact ----------------
#include "compact.cuh"
#include "smallmat.cuh"
#define FTA_CMP_BLOCK 256
#define FTA_CMP_ITEMS 8
#define FTA_CMP_CHUNK (FTA_CMP_BLOCK * FTA_CMP_ITEMS)
// pass 1: per-block count of nonzero flags
__global__ void __launch_bounds__(FTA_CMP_BLOCK) k_cmp_count(const uint8_t* flags, size_t n, unsigned int* bcount) {
    __shared__ unsigned int sm[FTA_CMP_BLOCK / 32];
    size_t base = (size_t)blockIdx.x * FTA_CMP_CHUNK + threadIdx.x * FTA_CMP_ITEMS;
    unsigned int c = 0;
#pragma unroll
    for (int k = 0; k < FTA_CMP_ITEMS; ++k) c += (base + k < n) && flags[base + k];
#pragma unroll
    for (int o = 16; o; o >>= 1) c += __shfl_xor_sync(0xffffffffu, c, o);
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = c;
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned int t = 0;
        for (int w = 0; w < FTA_CMP_BLOCK / 32; ++w) t += sm[w];
        bcount[blockIdx.x] = t;
    }
}
// pass 2: exclusive scan of block counts (one block, sequential chunks of 256 with warp scans)
__global__ void k_cmp_scan(unsigned int* bcount, int g, unsigned int* total) {
    __shared__ unsigned int wsum[8];
    unsigned int carry = 0;
    for (int base = 0; base < g; base += 256) {
        int i = base + threadIdx.x;
        unsigned int v = i < g ? bcount[i] : 0, x = v;
        int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { unsigned int y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
        if (lane == 31) wsum[w] = x;
        __syncthreads();
        unsigned int pre = 0;
        for (int k = 0; k < w; ++k) pre += wsum[k];
        unsigned int tot = 0;
        for (int k = 0; k < 8; ++k) tot += wsum[k];
        if (i < g) bcount[i] = carry + pre + x - v;
        carry += tot;
        __syncthreads();
    }
    if (threadIdx.x == 0) *total = carry;
}
// pass 3: write indices in stable order
__global__ void __launch_bounds__(FTA_CMP_BLOCK) k_cmp_write(const uint8_t* flags, size_t n, const unsigned int* boff, unsigned int* out) {
    __shared__ unsigned int sm[FTA_CMP_BLOCK / 32];
    size_t base = (size_t)blockIdx.x * FTA_CMP_CHUNK + threadIdx.x * FTA_CMP_ITEMS;
    unsigned int c = 0;
#pragma unroll
    for (int k = 0; k < FTA_CMP_ITEMS; ++k) c += (base + k < n) && flags[base + k];
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    unsigned int x = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { unsigned int y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
    if (lane == 31) sm[w] = x;
    __syncthreads();
    unsigned int pre = boff[blockIdx.x];
    for (int k = 0; k < w; ++k) pre += sm[k];
    unsigned int pos = pre + x - c;
#pragma unroll
    for (int k = 0; k < FTA_CMP_ITEMS; ++k)
        if ((base + k < n) && flags[base + k]) out[pos++] = (unsigned int)(base + k);
}
FTA_EXPORT int fta_compact(const uint8_t* flags, size_t n, unsigned int* out_idx, unsigned int* count, unsigned int* ws, void* st) {
    cudaStream_t s = (cudaStream_t)st;
    int g = fta_cdiv(n ? n : 1, FTA_CMP_CHUNK);
    k_cmp_count<<<g, FTA_CMP_BLOCK, 0, s>>>(flags, n, ws);
    k_cmp_scan<<<1, 256, 0, s>>>(ws, g, count);
    k_cmp_write<<<g, FTA_CMP_BLOCK, 0, s>>>(flags, n, ws, out_idx);
    FTA_LAUNCH_RETURN();
}
__global__ void k_append(const uint8_t* flags, size_t n, unsigned int* out, unsigned int* count, unsigned int cap) {
    for (size_t b = blockIdx.x * (size_t)blockDim.x; b < n; b += (size_t)gridDim.x * blockDim.x) {
        size_t i = b + threadIdx.x;
        bool p = i < n && flags[i];
        warp_append<unsigned int>(p, (unsigned int)i, out, count, cap);
    }
}
FTA_EXPORT int fta_append(const uint8_t* flags, size_t n, unsigned int* out, unsigned int* count, unsigned int cap, void* st) {
    cudaStream_t s = (cudaStream_t)st;
    cudaMemsetAsync(count, 0, 4, s);
    int g = fta_cdiv(n ? n : 1, 256); if (g > 4096) g = 4096;
    k_append<<<g, 256, 0, s>>>(flags, n, out, count, cap);
    FTA_LAUNCH_RETURN();
}

// ---------------- smallmat batched selftest / sim helper ----------------
// x[b] = A[b]^{-1} rhs[b] for N=6 systems, one thread per system (method 0 = Cholesky, 1 = LU).
template <int N>
__global__ void k_small_solve(const float* A, const float* rhs, float* x, int batch, int method) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch) return;
    SMat<float, N, N> M;
    SVec<float, N> r;
#pragma unroll
    for (int i = 0; i < N; ++i) {
        r[i] = rhs[(size_t)b * N + i];
#pragma unroll
        for (int j = 0; j < N; ++j) M[i][j] = A[(size_t)b * N * N + i * N + j];
    }
    SVec<float, N> y = method == 0 ? schol_solve(M, r) : slu_solve(M, r);
#pragma unroll
    for (int i = 0; i < N; ++i) x[(size_t)b * N + i] = y[i];
}
FTA_EXPORT int fta_small_solve(int n, const float* A, const float* rhs, float* x, int batch, int method, void* st) {
    cudaStream_t s = (cudaStream_t)st;
    int g = fta_cdiv(batch, 128);
    switch (n) {
        case 3: k_small_solve<3><<<g, 128, 0, s>>>(A, rhs, x, batch, method); break;
        case 6: k_small_solve<6><<<g, 128, 0, s>>>(A, rhs, x, batch, method); break;
        default: return (int)cudaErrorInvalidValue;
    }
    FTA_LAUNCH_RETURN();
}
__global__ void k_qrotate(const float* q, const float* v, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    SQuat<float> qq = qnormalize(SQuat<float>{q[4 * i], q[4 * i + 1], q[4 * i + 2], q[4 * i + 3]});
    SVec<float, 3> r = qrotate(qq, SVec<float, 3>{{v[3 * i], v[3 * i + 1], v[3 * i + 2]}});
    out[3 * i] = r[0]; out[3 * i + 1] = r[1]; out[3 * i + 2] = r[2];
}
FTA_EXPORT int fta_qrotate(const float* q, const float* v, float* out, int n, void* st) {
    k_qrotate<<<fta_cdiv(n, 128), 128, 0, (cudaStream_t)st>>>(q, v, out, n);
    FTA_LAUNCH_RETURN();
}
