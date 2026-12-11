# (env, value) 쌍마다 Triton 프로그램 하나가 지평선을 커널 안에서 역방향 스캔 (`triton-gae-kernel`)

- 분류: `kernel-fusion`
- 병목: `launch-overhead`, `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [Denys88/rl_games](../../analyses/Denys88__rl_games.md)

- 근거: [rl_games/triton_kernels/gae_kernel.py · _gae_kernel, _triton_gae (grid = (num_envs * value_size,))](https://github.com/Denys88/rl_games/blob/06188df27f4f292cff168f5d863a2f8283c95360/rl_games/triton_kernels/gae_kernel.py), [benchmarks/bench_triton_gae.py · 벤치](https://github.com/Denys88/rl_games/blob/06188df27f4f292cff168f5d863a2f8283c95360/benchmarks/bench_triton_gae.py)
- 학습에 쓰는 법: GAE 의 시간당 커널 H 회 실행을 1회로 — GPU 시뮬 PPO 에서 업데이트 전 단계 지연 제거
- 함정: horizon 이 constexpr 라 지평선 길이마다 재컴파일
- 함정: 추정: 프로그램당 스칼라 1개만 처리하므로 CTA 대부분 lane 이 놀아 env 수가 작으면 이득이 작다 — 블록당 여러 env 를 벡터로 처리하면 개선 여지
- 함정: RLG_NO_TRITON=1 로 파이썬 루프 대체 경로 유지, tests/test_triton_gae.py 로 대조

```
for t_fwd in range(horizon):          # horizon: tl.constexpr
    t = horizon - 1 - t_fwd
    delta = reward_t + gamma * nextvalue * nextnonterminal - value_t
    lastgaelam = delta + gamma * lam * nextnonterminal * lastgaelam
    tl.store(advs_ptr + adv_offset, lastgaelam)
```

