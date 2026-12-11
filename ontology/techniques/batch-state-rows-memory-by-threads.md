# mjBatch — 시뮬 상태는 nsim×nstate 행 표, mjData 는 스레드당(메모리∝스레드), 결과는 스레드 수와 무관하게 직렬 루프와 비트 동일 (`batch-state-rows-memory-by-threads`)

- 분류: `memory-layout`
- 병목: `correctness-risk`, `memory-capacity`
- 사용 저장소: 1개

## 사례

### [google-deepmind/mujoco](../../analyses/google-deepmind__mujoco.md)

- 근거: [include/mujoco/mjbatch.h · mjb_makeBatch / mjb_state / mjb_output](https://github.com/google-deepmind/mujoco/blob/c06da65a374a8cc6b849f06b3fca685d23d50ee2/include/mujoco/mjbatch.h), [doc/programming/simulation.rst · Batched simulation (siBatch)](https://github.com/google-deepmind/mujoco/blob/c06da65a374a8cc6b849f06b3fca685d23d50ee2/doc/programming/simulation.rst)
- 학습에 쓰는 법: CPU 환경 수천 개를 상태 행렬로 두고 워커가 행 로드·저장 — 정책 입력은 연속 배열 그대로.
- 함정: sleep·IPC 모델은 persistent batch(시뮬당 mjData) 필요

```
By default, a batch keeps one mjData per thread, which each thread reuses for the
simulations it runs, so memory scales with threads rather than simulations.
Results are bit-identical to a serial loop over one mjData per simulation, at any thread count.
```

