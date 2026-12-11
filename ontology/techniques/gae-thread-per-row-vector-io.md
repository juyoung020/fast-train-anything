# GAE/V-trace 를 행(env)당 스레드 1개 역방향 루프로, 16바이트 벡터 로드·저장 + 언롤 (`gae-thread-per-row-vector-io`)

- 분류: `kernel-structure`
- 병목: `launch-overhead`, `memory-bandwidth`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [PufferAI/PufferLib](../../analyses/PufferAI__PufferLib.md)

- 근거: [src/algo.cu · puff_advantage, adv_ld/adv_st (ADV_VEC_WIDTH = 16/sizeof(precision_t))](https://github.com/PufferAI/PufferLib/blob/64e45702080a4fd60873ba0fbd0de6f08a16520b/src/algo.cu), [tests/bench_puff_advantage.cu · 벤치](https://github.com/PufferAI/PufferLib/blob/64e45702080a4fd60873ba0fbd0de6f08a16520b/tests/bench_puff_advantage.cu)
- 학습에 쓰는 법: GAE 를 파이썬 루프·jax scan 대신 커널 1개로, 메모리는 행 주요(B,T) 배치로 둬 벡터 로드
- 함정: horizon 이 ADV_VEC_WIDTH 의 배수여야 함

```
constexpr int ADV_VEC_WIDTH = 16 / (int)sizeof(precision_t);
uint4 u = *(const uint4*)p;  // bf16 8개를 한 번에
float delta = rho_t * (next_r + gamma * next_v * nnt - v[i]);
lastlam = delta + gamma * lambda * c_t * lastlam * nnt;
```

