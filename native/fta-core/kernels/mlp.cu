// fused_mlp launchers (A3). See fused_mlp.cuh.
#include "fused_mlp.cuh"
using namespace nvcuda;

// C[BM x N] (fp32, smem, ldc) = A[BM x K] (bf16 smem row-major, lda) * W^T, W = [N][K] bf16 global.
FTA_D void mma_rows_xwT(const __nv_bfloat16* A, int lda, const __nv_bfloat16* W, int K, int N, float* C, int ldc) {
    // each warp owns one 16-column tile for all BM rows: the W fragment is loaded once and reused
    // for every 16-row tile (register reuse), A comes from smem
    constexpr int TM = FTA_MLP_BM / 16;
    int warp = threadIdx.x >> 5;
    for (int tn = warp; tn < N / 16; tn += FTA_MLP_WARPS) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[TM];
#pragma unroll
        for (int m = 0; m < TM; ++m) wmma::fill_fragment(acc[m], 0.f);
        for (int k = 0; k < K; k += 16) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b;
            wmma::load_matrix_sync(b, W + (size_t)tn * 16 * K + k, K);
#pragma unroll
            for (int m = 0; m < TM; ++m) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a;
                wmma::load_matrix_sync(a, A + m * 16 * lda + k, lda);
                wmma::mma_sync(acc[m], a, b, acc[m]);
            }
        }
#pragma unroll
        for (int m = 0; m < TM; ++m) wmma::store_matrix_sync(C + m * 16 * ldc + tn * 16, acc[m], ldc, wmma::mem_row_major);
    }
}

// forward: x [B][in_dim] fp32 -> out [B][out_dim] fp32 (ld_out). save (optional): bf16 layer inputs.
__global__ void __launch_bounds__(FTA_MLP_WARPS * 32) k_mlp_fwd(FtaMlpDesc d, const __nv_bfloat16* wq, const float* p32, const float* x, int B,
                                                              const float* nmean, const float* ninv, float* out, int ld_out, __nv_bfloat16* save) {
    extern __shared__ __align__(128) uint8_t sm[];
    const int ldh = d.maxw + FTA_MLP_PAD_H, ldz = d.maxw + FTA_MLP_PAD_Z;
    __nv_bfloat16* H[2] = {(__nv_bfloat16*)sm, (__nv_bfloat16*)sm + FTA_MLP_BM * ldh};
    float* Z = (float*)(sm + 2 * FTA_MLP_BM * ldh * 2);
    int r0 = blockIdx.x * FTA_MLP_BM;
    // prologue: normalise + cast, zero padding (fused-preprocess-kernel)
    int P0 = d.pdim[0];
    for (int i = threadIdx.x; i < FTA_MLP_BM * P0; i += blockDim.x) {
        int r = i / P0, c = i % P0;
        float v = 0.f;
        if (r0 + r < B && c < d.in_dim) {
            v = x[(size_t)(r0 + r) * d.in_dim + c];
            if (nmean) v = (v - nmean[c]) * ninv[c];
        }
        __nv_bfloat16 h = __float2bfloat16_rn(v);
        H[0][r * ldh + c] = h;
        if (save && r0 + r < B) save[d.soff[0] + (size_t)(r0 + r) * P0 + c] = h;
    }
    __syncthreads();
    int cur = 0;
    for (int l = 0; l < d.nl; ++l) {
        int K = d.pdim[l], N = d.pdim[l + 1];
        mma_rows_xwT(H[cur], ldh, wq + d.woff[l], K, N, Z, ldz);
        __syncthreads();
        bool last = l == d.nl - 1;
        for (int i = threadIdx.x; i < FTA_MLP_BM * N; i += blockDim.x) {
            int r = i / N, c = i % N;
            float z = Z[r * ldz + c] + p32[d.boff[l] + c];
            if (last) {
                if (r0 + r < B && c < d.out_dim) out[(size_t)(r0 + r) * ld_out + c] = z;  // fp32 head
            } else {
                __nv_bfloat16 h = __float2bfloat16_rn(fta_act(d.act, z));
                H[cur ^ 1][r * ldh + c] = h;
                if (save && r0 + r < B) save[d.soff[l + 1] + (size_t)(r0 + r) * N + c] = h;
            }
        }
        __syncthreads();
        cur ^= 1;
    }
}

// backward: dout [B][ld_dout] fp32 (first out_dim columns) -> per-block partials ws[block][param_len]
// (+ optional dx [B][in_dim] w.r.t. the raw input, through the normalisation).
__global__ void __launch_bounds__(FTA_MLP_WARPS * 32) k_mlp_bwd(FtaMlpDesc d, const __nv_bfloat16* wq, const __nv_bfloat16* save, const float* dout, int ld_dout,
                                                              int B, float* ws, float* dx, const float* ninv) {
    extern __shared__ __align__(128) uint8_t sm[];
    const int ldh = d.maxw + FTA_MLP_PAD_H, ldz = d.maxw + FTA_MLP_PAD_Z;
    __nv_bfloat16* G = (__nv_bfloat16*)sm;  // dZ (bf16) [BM][ldh]
    __nv_bfloat16* Hs = G + FTA_MLP_BM * ldh;  // layer input tile (bf16) [BM][ldh]
    float* Z = (float*)(sm + 2 * FTA_MLP_BM * ldh * 2);  // dZ fp32 / dH fp32
    int r0 = blockIdx.x * FTA_MLP_BM;
    float* wsb = ws + (size_t)blockIdx.x * d.param_len;
    int warp = threadIdx.x >> 5;
    int L = d.nl;
    {
        int N = d.pdim[L];
        for (int i = threadIdx.x; i < FTA_MLP_BM * N; i += blockDim.x) {
            int r = i / N, c = i % N;
            float g = (r0 + r < B && c < d.out_dim) ? dout[(size_t)(r0 + r) * ld_dout + c] : 0.f;
            Z[r * ldz + c] = g;
            G[r * ldh + c] = __float2bfloat16_rn(g);
        }
    }
    __syncthreads();
    for (int l = L - 1; l >= 0; --l) {
        int K = d.pdim[l], N = d.pdim[l + 1];
        // stage layer input H_l (rows beyond B are zero)
        for (int i = threadIdx.x; i < FTA_MLP_BM * K; i += blockDim.x) {
            int r = i / K, c = i % K;
            Hs[r * ldh + c] = (r0 + r < B) ? save[d.soff[l] + (size_t)(r0 + r) * K + c] : __float2bfloat16_rn(0.f);
        }
        // db partial (fp32 dZ, fixed row order)
        for (int c = threadIdx.x; c < N; c += blockDim.x) {
            float s = 0.f;
            for (int r = 0; r < FTA_MLP_BM; ++r) s += Z[r * ldz + c];
            wsb[d.boff[l] + c] = s;
        }
        __syncthreads();
        // dW partial [N][K] = dZ^T (N x BM) . H_l (BM x K)
        int tiles = (N / 16) * (K / 16);
        for (int t = warp; t < tiles; t += FTA_MLP_WARPS) {
            int tn = t / (K / 16), tk = t % (K / 16);
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.f);
#pragma unroll
            for (int kk = 0; kk < FTA_MLP_BM; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::col_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> b;
                wmma::load_matrix_sync(a, G + kk * ldh + tn * 16, ldh);
                wmma::load_matrix_sync(b, Hs + kk * ldh + tk * 16, ldh);
                wmma::mma_sync(acc, a, b, acc);
            }
            wmma::store_matrix_sync(wsb + d.woff[l] + tn * 16 * K + tk * 16, acc, K, wmma::mem_row_major);
        }
        if (l == 0 && !dx) break;
        __syncthreads();
        // dH [BM][K] = dZ (BM x N) . W_l (N x K)
        const __nv_bfloat16* W = wq + d.woff[l];
        constexpr int TM = FTA_MLP_BM / 16;
        for (int tk = warp; tk < K / 16; tk += FTA_MLP_WARPS) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[TM];
#pragma unroll
            for (int m = 0; m < TM; ++m) wmma::fill_fragment(acc[m], 0.f);
            for (int n = 0; n < N; n += 16) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> b;
                wmma::load_matrix_sync(b, W + (size_t)n * K + tk * 16, K);
#pragma unroll
                for (int m = 0; m < TM; ++m) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a;
                    wmma::load_matrix_sync(a, G + m * 16 * ldh + n, ldh);
                    wmma::mma_sync(acc[m], a, b, acc[m]);
                }
            }
#pragma unroll
            for (int m = 0; m < TM; ++m) wmma::store_matrix_sync(Z + m * 16 * ldz + tk * 16, acc[m], ldz, wmma::mem_row_major);
        }
        __syncthreads();
        if (l == 0) {
            for (int i = threadIdx.x; i < FTA_MLP_BM * d.in_dim; i += blockDim.x) {
                int r = i / d.in_dim, c = i % d.in_dim;
                if (r0 + r < B) dx[(size_t)(r0 + r) * d.in_dim + c] = Z[r * ldz + c] * (ninv ? ninv[c] : 1.f);
            }
            break;
        }
        // dZ_{l-1} = dH * act'(H_l), H_l = post-activation of layer l-1
        for (int i = threadIdx.x; i < FTA_MLP_BM * K; i += blockDim.x) {
            int r = i / K, c = i % K;
            float g = Z[r * ldz + c] * fta_dact(d.act, __bfloat162float(Hs[r * ldh + c]));
            Z[r * ldz + c] = g;
            G[r * ldh + c] = __float2bfloat16_rn(g);
        }
        __syncthreads();
    }
}

// grad[p] += sum_b ws[b][p], b in order (deterministic, batch-size independent order per block).
__global__ void k_colsum(const float* ws, int nb, int len, float* grad) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= len) return;
    float s = 0.f;
    for (int b = 0; b < nb; ++b) s += ws[(size_t)b * len + p];
    grad[p] += s;
}

// opt in to the dynamic smem this shape needs (host-side attribute, capture-safe), once per size
static void fta_mlp_smem_optin(int smem) {
    static int done = 48 * 1024;
    if (smem > done) {
        cudaFuncSetAttribute(k_mlp_fwd, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        cudaFuncSetAttribute(k_mlp_bwd, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        done = smem;
    }
}
FTA_EXPORT int fta_mlp_forward(const FtaMlpDesc* d, const void* wq, const float* p32, const float* x, int B, const float* nmean, const float* ninv,
                               float* out, int ld_out, void* save, void* st) {
    if (B <= 0) return 0;
    int smem = fta_mlp_smem_bytes(d->maxw);
    fta_mlp_smem_optin(smem);
    k_mlp_fwd<<<fta_cdiv(B, FTA_MLP_BM), FTA_MLP_WARPS * 32, smem, (cudaStream_t)st>>>(*d, (const __nv_bfloat16*)wq, p32, x, B, nmean, ninv, out, ld_out, (__nv_bfloat16*)save);
    FTA_LAUNCH_RETURN();
}
FTA_EXPORT int fta_mlp_backward(const FtaMlpDesc* d, const void* wq, const void* save, const float* dout, int ld_dout, int B, float* ws, float* grad,
                                float* dx, const float* ninv, void* st) {
    if (B <= 0) return 0;
    int smem = fta_mlp_smem_bytes(d->maxw);
    fta_mlp_smem_optin(smem);
    int nb = fta_cdiv(B, FTA_MLP_BM);
    cudaStream_t s = (cudaStream_t)st;
    k_mlp_bwd<<<nb, FTA_MLP_WARPS * 32, smem, s>>>(*d, (const __nv_bfloat16*)wq, (const __nv_bfloat16*)save, dout, ld_dout, B, ws, dx, ninv);
    k_colsum<<<fta_cdiv(d->param_len, 256), 256, 0, s>>>(ws, nb, d->param_len, grad);
    FTA_LAUNCH_RETURN();
}
