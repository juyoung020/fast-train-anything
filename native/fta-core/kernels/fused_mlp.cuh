// fused_mlp part (A3): a small MLP forward/backward with every layer in one kernel.
//  - bf16 tensor-core MMA (WMMA m16n16k16 fragments), fp32 accumulation, fp32 bias/epilogue,
//    fp32 output head (logits/value), bf16 activations staged in shared memory between layers.
//  - Weights are read from the packed bf16 copy that fused_adamw writes once per optimizer step
//    (per layer W[out_pad][in_pad] then b[out_pad], widths padded to 16), so there is no per-step
//    repack or cast.
//  - Input prologue applies optional observation normalisation (x - mean) * inv_std and the
//    bf16 cast while staging into smem.
//  - Inference mode saves nothing; training mode saves each layer's bf16 input for backward.
//  - Backward recomputes act' from the saved post-activations (tanh: 1-h^2, relu: h>0), writes
//    per-block weight/bias gradient partials (fp32) that a fixed-order column reduction adds into
//    the flat fp32 grad buffer (deterministic, no atomics).
// Rows are independent and processed with the same instruction sequence whatever the batch size,
// so a row's outputs are bitwise identical between the rollout call and the update call.
#pragma once
#include "common.cuh"
#include <mma.h>

#define FTA_MLP_MAXL 8
#define FTA_MLP_BM 32
#define FTA_MLP_WARPS 4
#define FTA_MLP_PAD_H 8   // bf16 row padding (smem-row-padding)
#define FTA_MLP_PAD_Z 4   // fp32 row padding

enum FtaAct { FTA_ACT_IDENTITY = 0, FTA_ACT_TANH = 1, FTA_ACT_RELU = 2 };

struct FtaMlpDesc {
    int nl;                       // layers
    int in_dim, out_dim;          // logical input / output widths
    int pdim[FTA_MLP_MAXL + 1];   // padded widths (multiples of 16)
    int woff[FTA_MLP_MAXL];       // element offset of W_l in the packed buffer
    int boff[FTA_MLP_MAXL];       // element offset of b_l
    int soff[FTA_MLP_MAXL];       // saved-activation offset of layer l input, per row stride pdim[l]
    int act;                      // hidden activation
    int maxw;                     // max padded width
    int param_len;
};

FTA_D float fta_act(int a, float z) { return a == FTA_ACT_TANH ? tanhf(z) : a == FTA_ACT_RELU ? fmaxf(z, 0.f) : z; }
FTA_D float fta_dact(int a, float h) { return a == FTA_ACT_TANH ? 1.f - h * h : a == FTA_ACT_RELU ? (h > 0.f ? 1.f : 0.f) : 1.f; }

FTA_HD int fta_mlp_smem_bytes(int maxw) {
    return 2 * FTA_MLP_BM * (maxw + FTA_MLP_PAD_H) * 2 + FTA_MLP_BM * (maxw + FTA_MLP_PAD_Z) * 4;
}
