// ppo_loss + gae (A3).
#include "common.cuh"
#include "reduce.cuh"

struct FtaPpoCfg {
    int B, A, ld;            // rows, actions, row stride of logits/value/dout (value at column A)
    float clip, vclip;       // policy clip eps, value clip eps (vclip <= 0: unclipped value loss)
    float vf_coef, ent_coef;
    int symmetric_clip;      // 1: lower bound 1/(1+eps) instead of 1-eps
    int norm_adv;            // 1: normalise advantages with stats (count, mean, M2), unbiased std
};
#define FTA_PPO_STATS 6      // loss, pg_loss, v_loss, entropy, approx_kl, clipfrac
#define FTA_PPO_WPB 8        // warps (rows in flight) per block

// One warp per row: logits in registers (lane-strided), logsumexp via exp2 with max subtraction,
// taken-action logp, entropy, ratio in the log domain, clipped surrogate, value loss, and
// dlogits/dvalue written in the same pass. Per-block stat partials (fixed order).
__global__ void __launch_bounds__(FTA_PPO_WPB * 32) k_ppo(FtaPpoCfg c, const float* out, const int* act, const float* old_logp, const float* adv,
                                                         const float* ret, const float* old_v, const float* adv_stats, float* dout, float* partials,
                                                         FtaStepCtl* ctl) {
    __shared__ float st[FTA_PPO_WPB][FTA_PPO_STATS];
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    int row = blockIdx.x * FTA_PPO_WPB + w;
    float s[FTA_PPO_STATS] = {0, 0, 0, 0, 0, 0};
    const float L2E = 1.4426950408889634f, LN2 = 0.6931471805599453f;
    float invB = 1.f / (float)c.B;
    if (row < c.B) {
        const float* z = out + (size_t)row * c.ld;
        float mx = -INFINITY;
        for (int a = lane; a < c.A; a += 32) mx = fmaxf(mx, z[a]);
#pragma unroll
        for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        float se = 0.f, sez = 0.f;
        for (int a = lane; a < c.A; a += 32) { float e = exp2f((z[a] - mx) * L2E); se += e; sez += e * (z[a] - mx); }
#pragma unroll
        for (int o = 16; o; o >>= 1) { se += __shfl_xor_sync(0xffffffffu, se, o); sez += __shfl_xor_sync(0xffffffffu, sez, o); }
        float lse = mx + log2f(se) * LN2;
        float ise = 1.f / se;
        float ent = lse - mx - sez * ise;  // H = lse - sum p z
        int at = act[row];
        float logp = z[at] - lse;
        float adv_r = adv[row];
        if (c.norm_adv) {
            float n = adv_stats[0], mean = adv_stats[1], var = adv_stats[2] / fmaxf(n - 1.f, 1.f);
            adv_r = (adv_r - mean) / (sqrtf(var) + 1e-8f);
        }
        float logr = logp - old_logp[row];
        float ratio = expf(logr);
        float lo = c.symmetric_clip ? 1.f / (1.f + c.clip) : 1.f - c.clip, hi = 1.f + c.clip;
        float rc = fminf(fmaxf(ratio, lo), hi);
        float l1 = -adv_r * ratio, l2 = -adv_r * rc;
        float pg = fmaxf(l1, l2);
        // d pg / d logp: unclipped branch active (or inside the clip range) -> -adv*ratio
        float dlogp = (l1 >= l2) ? -adv_r * ratio : 0.f;
        float v = z[c.A], R = ret[row];
        float vl, dv;
        if (c.vclip > 0.f) {
            float ov = old_v[row];
            float d = fminf(fmaxf(v - ov, -c.vclip), c.vclip);
            float vc = ov + d;
            float u1 = (v - R) * (v - R), u2 = (vc - R) * (vc - R);
            vl = 0.5f * fmaxf(u1, u2);
            dv = (u1 >= u2) ? (v - R) : ((v - ov > -c.vclip && v - ov < c.vclip) ? (vc - R) : 0.f);
        } else {
            vl = 0.5f * (v - R) * (v - R);
            dv = v - R;
        }
        // dlogits: (1/B)[dlogp (onehot - p) + ent_coef * p (log p + H)]
        float* g = dout + (size_t)row * c.ld;
        for (int a = lane; a < c.A; a += 32) {
            float p = exp2f((z[a] - mx) * L2E) * ise;
            float lp = z[a] - lse;
            g[a] = invB * (dlogp * ((a == at ? 1.f : 0.f) - p) + c.ent_coef * p * (lp + ent));
        }
        if (lane == 0) {
            g[c.A] = invB * c.vf_coef * dv;
            float loss = pg - c.ent_coef * ent + c.vf_coef * vl;
            s[0] = loss; s[1] = pg; s[2] = vl; s[3] = ent; s[4] = (ratio - 1.f) - logr;
            s[5] = fabsf(ratio - 1.f) > c.clip ? 1.f : 0.f;
            if (!isfinite(loss) && ctl) ctl->nonfinite = 1;
        }
    }
    if (lane == 0)
        for (int k = 0; k < FTA_PPO_STATS; ++k) st[w][k] = s[k];
    __syncthreads();
    if (threadIdx.x < FTA_PPO_STATS) {
        float t = 0.f;
        for (int k = 0; k < FTA_PPO_WPB; ++k) t += st[k][threadIdx.x];
        partials[(size_t)blockIdx.x * FTA_PPO_STATS + threadIdx.x] = t;
    }
}
__global__ void k_ppo_final(const float* partials, int nb, float invB, float* stats) {
    int k = threadIdx.x;
    if (k >= FTA_PPO_STATS) return;
    float t = 0.f;
    for (int b = 0; b < nb; ++b) t += partials[(size_t)b * FTA_PPO_STATS + k];
    stats[k] = t * invB;
}
FTA_EXPORT int fta_ppo_loss(const FtaPpoCfg* c, const float* out, const int* act, const float* old_logp, const float* adv, const float* ret, const float* old_v,
                            const float* adv_stats, float* dout, float* partials, float* stats, void* ctl, void* st) {
    if (c->B <= 0) return 0;
    cudaStream_t s = (cudaStream_t)st;
    int nb = fta_cdiv(c->B, FTA_PPO_WPB);
    k_ppo<<<nb, FTA_PPO_WPB * 32, 0, s>>>(*c, out, act, old_logp, adv, ret, old_v, adv_stats, dout, partials, (FtaStepCtl*)ctl);
    k_ppo_final<<<1, 32, 0, s>>>(partials, nb, 1.f / (float)c->B, stats);
    FTA_LAUNCH_RETURN();
}

// GAE, one thread per env walking T backward inside the kernel (one launch for the whole
// rollout), time-major [T][B] so each step's loads are coalesced across envs.
//   mode 0 (same-step): term[t]/trunc[t] flag the transition t -> t+1 as the episode's last.
//   mode 1 (next-step, CleanRL): done[t] marks obs[t] as the first of a new episode; the mask for
//          step t is 1 - done[t+1] (next_done for the last step); truncation is not separated.
// trunc_value[t] (optional) = V(final obs of a truncated episode): truncation bootstraps from it.
__global__ void k_gae(const float* r, const float* v, const float* last_v, const uint8_t* term, const uint8_t* trunc, const float* trunc_value,
                      const uint8_t* next_done, float* adv, float* ret, int T, int B, float gamma, float lam, int mode) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= B) return;
    float a = 0.f;
    float nv = last_v[e];
    for (int t = T - 1; t >= 0; --t) {
        size_t i = (size_t)t * B + e;
        float vt = v[i];
        float delta, cont;
        if (mode == 1) {
            float nonterm = 1.f - (float)(t == T - 1 ? next_done[e] : term[i + B]);
            delta = __fsub_rn(__fadd_rn(r[i], __fmul_rn(__fmul_rn(gamma, nv), nonterm)), vt);
            cont = nonterm;
        } else {
            bool te = term[i] != 0, tr = trunc ? trunc[i] != 0 : false;
            float boot = tr && trunc_value ? trunc_value[i] : nv;
            float nt = te ? 0.f : 1.f;
            if (tr && !trunc_value) nt = 0.f;
            delta = __fsub_rn(__fadd_rn(r[i], __fmul_rn(__fmul_rn(gamma, boot), nt)), vt);
            cont = (te || tr) ? 0.f : 1.f;
        }
        a = __fadd_rn(delta, __fmul_rn(__fmul_rn(__fmul_rn(gamma, lam), cont), a));
        adv[i] = a;
        ret[i] = __fadd_rn(a, vt);
        nv = vt;
    }
}
FTA_EXPORT int fta_gae(const float* r, const float* v, const float* last_v, const uint8_t* term, const uint8_t* trunc, const float* trunc_value, const uint8_t* next_done,
                       float* adv, float* ret, int T, int B, float gamma, float lam, int mode, void* st) {
    k_gae<<<fta_cdiv(B, 128), 128, 0, (cudaStream_t)st>>>(r, v, last_v, term, trunc, trunc_value, next_done, adv, ret, T, B, gamma, lam, mode);
    FTA_LAUNCH_RETURN();
}
