# 배치에서 한 시뮬 오류는 그 시뮬만 이전 상태 유지·상태 플래그, 나머지는 계속(오류 trap) (`per-sim-error-isolation`)

- 분류: `training-loop`
- 병목: `correctness-risk`, `tail-latency`
- 사용 저장소: 1개

## 사례

### [google-deepmind/mujoco](../../analyses/google-deepmind__mujoco.md)

- 근거: [src/batch/batch.cc · trap errors (tls_jmp)](https://github.com/google-deepmind/mujoco/blob/c06da65a374a8cc6b849f06b3fca685d23d50ee2/src/batch/batch.cc), [doc/programming/simulation.rst · mjb_status / mjb_error](https://github.com/google-deepmind/mujoco/blob/c06da65a374a8cc6b849f06b3fca685d23d50ee2/doc/programming/simulation.rst)
- 학습에 쓰는 법: 발산한 환경 하나로 배치 전체를 멈추지 말고 플래그 후 리셋.

