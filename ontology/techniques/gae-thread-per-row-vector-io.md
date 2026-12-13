# GAE/V-trace as one backward-loop thread per row (env), 16-byte vector loads/stores + unrolling (`gae-thread-per-row-vector-io`)

- Category: `kernel-structure`
- Bottleneck: `launch-overhead`, `memory-bandwidth`
- Repositories: 1

Also known as: GAE/V-trace as a one-thread-per-row (env) backward loop with 16-byte vector loads/stores + unrolling

## Cases

### [PufferAI/PufferLib](../../analyses/PufferAI__PufferLib.md)

- Evidence: [src/algo.cu · puff_advantage, adv_ld/adv_st (ADV_VEC_WIDTH = 16/sizeof(precision_t))](https://github.com/PufferAI/PufferLib/blob/64e45702080a4fd60873ba0fbd0de6f08a16520b/src/algo.cu), [tests/bench_puff_advantage.cu · bench](https://github.com/PufferAI/PufferLib/blob/64e45702080a4fd60873ba0fbd0de6f08a16520b/tests/bench_puff_advantage.cu)
- Use in training: Do GAE in one kernel instead of a Python loop or jax scan, with memory in row-major (B,T) layout for vector loads
- Pitfalls: horizon must be a multiple of ADV_VEC_WIDTH

```
constexpr int ADV_VEC_WIDTH = 16 / (int)sizeof(precision_t);
uint4 u = *(const uint4*)p;  // 8 bf16 at once
float delta = rho_t * (next_r + gamma * next_v * nnt - v[i]);
lastlam = delta + gamma * lambda * c_t * lastlam * nnt;
```

