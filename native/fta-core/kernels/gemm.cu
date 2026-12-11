// gemm_lt (A3): cuBLASLt matmul with fused epilogues, row-major semantics
//   D[M][N] = epi(alpha * A[M][K] . op(B) + bias[N]) + beta * C
// op(B) = B[K][N] (trans_b = 0) or B[N][K]^T (trans_b = 1). Algorithm chosen once per plan
// (heuristic top-k, optionally timed), never inside the step; plans may be cached to a file.
#include "common.cuh"
#include <cublasLt.h>
#include <stdio.h>
#include <string.h>

struct FtaLtPlan {
    cublasLtMatmulDesc_t desc;
    cublasLtMatrixLayout_t la, lb, lc, ld;
    cublasLtMatmulAlgo_t algo;
    size_t ws_need;
    int epi;
};

FTA_EXPORT int fta_lt_create(void** h) { return (int)cublasLtCreate((cublasLtHandle_t*)h); }
FTA_EXPORT int fta_lt_destroy(void* h) { return (int)cublasLtDestroy((cublasLtHandle_t)h); }
FTA_EXPORT size_t fta_lt_version() { return cublasLtGetVersion(); }

static cudaDataType_t ty(int t) { return t == 1 ? CUDA_R_16BF : CUDA_R_32F; }

// types: 0 = f32, 1 = bf16. epi: cublasLtEpilogue_t value. compute: 0 = 32F, 1 = 32F_FAST_TF32.
// algo_in: optional 64-byte algo to reuse (cache hit); algo_out: chosen algo bytes.
// time_topk > 0: time that many heuristic candidates on `st` with the given buffers (setup only).
FTA_EXPORT int fta_lt_plan(void* h, void** out, int M, int N, int K, int trans_b, int ta, int tb, int tc, int td, int epi, int compute, size_t ws_limit,
                           const void* algo_in, void* algo_out, int time_topk, const void* A, const void* B, void* C, void* D, const void* bias, void* ws,
                           void* st) {
    FtaLtPlan* p = new FtaLtPlan();
    cublasStatus_t s;
    cublasComputeType_t ct = compute == 1 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
    if ((s = cublasLtMatmulDescCreate(&p->desc, ct, CUDA_R_32F))) { delete p; return 1000 + (int)s; }
    // column-major view: D^T(N x M) = op(B)^T (N x K) . A^T (K x M)
    cublasOperation_t opA = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N, opB = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(p->desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
    cublasLtMatmulDescSetAttribute(p->desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
    cublasLtEpilogue_t e = (cublasLtEpilogue_t)epi;
    cublasLtMatmulDescSetAttribute(p->desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &e, sizeof(e));
    if (bias) {
        cublasLtMatmulDescSetAttribute(p->desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias));
        cudaDataType_t bt = CUDA_R_32F;
        cublasLtMatmulDescSetAttribute(p->desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bt, sizeof(bt));
    }
    p->epi = epi;
    // B row-major [K][N] -> col-major N x K, ld N ; B row-major [N][K] -> col-major K x N, ld K (transposed by opA)
    if (trans_b) cublasLtMatrixLayoutCreate(&p->la, ty(tb), K, N, K);
    else cublasLtMatrixLayoutCreate(&p->la, ty(tb), N, K, N);
    cublasLtMatrixLayoutCreate(&p->lb, ty(ta), K, M, K);
    cublasLtMatrixLayoutCreate(&p->lc, ty(tc), N, M, N);
    cublasLtMatrixLayoutCreate(&p->ld, ty(td), N, M, N);
    cublasLtMatmulPreference_t pref;
    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_limit, sizeof(ws_limit));
    if (algo_in) {
        memcpy(&p->algo, algo_in, sizeof(p->algo));
        cublasLtMatmulHeuristicResult_t chk;
        if (cublasLtMatmulAlgoCheck((cublasLtHandle_t)h, p->desc, p->la, p->lb, p->lc, p->ld, &p->algo, &chk) == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= ws_limit) {
            p->ws_need = chk.workspaceSize;
            cublasLtMatmulPreferenceDestroy(pref);
            memcpy(algo_out, &p->algo, sizeof(p->algo));
            *out = p;
            return 0;
        }
    }
    cublasLtMatmulHeuristicResult_t res[16];
    int got = 0;
    int want = time_topk > 1 ? (time_topk > 16 ? 16 : time_topk) : 1;
    s = cublasLtMatmulAlgoGetHeuristic((cublasLtHandle_t)h, p->desc, p->la, p->lb, p->lc, p->ld, pref, want, res, &got);
    cublasLtMatmulPreferenceDestroy(pref);
    if (s || got == 0) { delete p; return 2000 + (int)s; }
    int best = 0;
    if (time_topk > 1 && got > 1 && A) {
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0); cudaEventCreate(&e1);
        float bt = 1e30f, alpha = 1.f, beta = 0.f;
        for (int i = 0; i < got; ++i) {
            for (int r = 0; r < 2; ++r) cublasLtMatmul((cublasLtHandle_t)h, p->desc, &alpha, B, p->la, A, p->lb, &beta, C, p->lc, D, p->ld, &res[i].algo, ws, res[i].workspaceSize, (cudaStream_t)st);
            cudaEventRecord(e0, (cudaStream_t)st);
            for (int r = 0; r < 10; ++r) cublasLtMatmul((cublasLtHandle_t)h, p->desc, &alpha, B, p->la, A, p->lb, &beta, C, p->lc, D, p->ld, &res[i].algo, ws, res[i].workspaceSize, (cudaStream_t)st);
            cudaEventRecord(e1, (cudaStream_t)st);
            cudaEventSynchronize(e1);
            float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
            if (ms < bt) { bt = ms; best = i; }
        }
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        cudaGetLastError();
    }
    p->algo = res[best].algo;
    p->ws_need = res[best].workspaceSize;
    memcpy(algo_out, &p->algo, sizeof(p->algo));
    *out = p;
    return 0;
}
FTA_EXPORT size_t fta_lt_ws_need(void* plan) { return ((FtaLtPlan*)plan)->ws_need; }
FTA_EXPORT int fta_lt_run(void* h, void* plan, float alpha, const void* A, const void* B, float beta, const void* C, void* D, const void* bias, void* ws,
                          size_t ws_size, void* st) {
    FtaLtPlan* p = (FtaLtPlan*)plan;
    if (bias) cublasLtMatmulDescSetAttribute(p->desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias));
    cublasStatus_t s = cublasLtMatmul((cublasLtHandle_t)h, p->desc, &alpha, B, p->la, A, p->lb, &beta, C, p->lc, D, p->ld, &p->algo, ws, ws_size, (cudaStream_t)st);
    return s ? 3000 + (int)s : 0;
}
FTA_EXPORT void fta_lt_plan_destroy(void* plan) {
    FtaLtPlan* p = (FtaLtPlan*)plan;
    cublasLtMatrixLayoutDestroy(p->la); cublasLtMatrixLayoutDestroy(p->lb); cublasLtMatrixLayoutDestroy(p->lc); cublasLtMatrixLayoutDestroy(p->ld);
    cublasLtMatmulDescDestroy(p->desc);
    delete p;
}
