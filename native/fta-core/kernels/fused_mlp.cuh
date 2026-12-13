#pragma once
#include "common.cuh"
#include <mma.h>

#define FTA_MLP_MAXL 8
#define FTA_MLP_BM 32
#define FTA_MLP_WARPS 4
#define FTA_MLP_PAD_H 8
#define FTA_MLP_PAD_Z 4

enum FtaAct { FTA_ACT_IDENTITY = 0, FTA_ACT_TANH = 1, FTA_ACT_RELU = 2 };

struct FtaMlpDesc {
    int nl;
    int in_dim, out_dim;
    int pdim[FTA_MLP_MAXL + 1];
    int woff[FTA_MLP_MAXL];
    int boff[FTA_MLP_MAXL];
    int soff[FTA_MLP_MAXL];
    int act;
    int maxw;
    int param_len;
};

FTA_D float fta_act(int a, float z) { return a == FTA_ACT_TANH ? tanhf(z) : a == FTA_ACT_RELU ? fmaxf(z, 0.f) : z; }
FTA_D float fta_dact(int a, float h) { return a == FTA_ACT_TANH ? 1.f - h * h : a == FTA_ACT_RELU ? (h > 0.f ? 1.f : 0.f) : 1.f; }

FTA_HD int fta_mlp_smem_bytes(int maxw) {
    return 2 * FTA_MLP_BM * (maxw + FTA_MLP_PAD_H) * 2 + FTA_MLP_BM * (maxw + FTA_MLP_PAD_Z) * 4;
}
