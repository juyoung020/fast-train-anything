# 단순화 전후 잔차가 비트 동일한지 실제 모델(DFN 등)에 무작위 입력 스윕으로 검사 (`bit-determinism-test`)

- 분류: `verification`
- 병목: `correctness-risk`
- 사용 저장소: 4개

다른 이름: CPU 단일 스레드 백엔드를 비트 기준, GPU는 허용오차 게이트 / deterministic 인자를 가진 커널 factory 를 찾아 두 번 실행 비트 비교 / 같은 장치 두 번 실행 비트 동일 / 단순화 전후 잔차가 비트 동일한지 실제 모델(DFN 등)에 무작위 입력 스윕으로 검사

## 사례

### [breuerpeter/nexus](../../analyses/breuerpeter__nexus.md)

- 근거: [docs/design/execution.md · ## Determinism](https://github.com/breuerpeter/nexus/blob/69cfbf86b6f87bffa21ecb9f3b1a4f5ace5a091e/docs/design/execution.md)
- 학습에 쓰는 법: RL 환경 회귀 테스트는 CPU 단일 스레드 빌드로 두 번 돌려 비트 비교하고 GPU는 허용오차로만 본다
- 함정: mujoco-warp 접촉 풀이의 float atomic 순서가 경쟁적이라 GPU 접촉 시뮬은 1 ULP 차이가 혼돈적으로 커진다
- 함정: PX4 다중 스레드 작업큐 순서 때문에 실제 PX4 SITL은 비트 재현 불가 → 기록한 액추에이터 스트림 개루프 재생으로 대체

### [google-deepmind/mujoco_warp](../../analyses/google-deepmind__mujoco_warp.md)

- 근거: [mujoco_warp/_src/determinism_test.py · (결정성 테스트)](https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/mujoco_warp/_src/determinism_test.py)
- 학습에 쓰는 법: 학습 재현성이 필요하면 결정적 변형 커널과 비트 비교 테스트를 둔다.
- 함정: atomic 순서 의존 필드는 제외

### [pybamm-team/PyBaMM](../../analyses/pybamm-team__PyBaMM.md)

- 근거: [packages/pybamm-rust/pybamm-core/tests/test_residual_bit_exactness.rs · CompiledModel::new 단순화 비트 동일성](https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm-rust/pybamm-core/tests/test_residual_bit_exactness.rs), [packages/pybamm-rust/pybamm-core/tests/proptest_tangent_fd.rs · AD 대 유한차분 property test](https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm-rust/pybamm-core/tests/proptest_tangent_fd.rs)
- 학습에 쓰는 법: 코드 생성·재작성 최적화는 원본 평가와 비트 대조, AD 는 유한차분과 property test

```
//! CompiledModel::new simplifies the rhs before compiling it; on real models that must move
//! no bits against a direct evaluation of the unsimplified DAG.
```

### [tangency-labs/fieldcraft](../../analyses/tangency-labs__fieldcraft.md)

- 근거: [docs/manual/fluid/gpu.md · the_les_kernels_are_deterministic_on_their_device](https://github.com/tangency-labs/fieldcraft/blob/dbb53a530d0bc577d89ce1a2c39973b3c30b9151/docs/manual/fluid/gpu.md)
- 학습에 쓰는 법: GPU 환경 커널이 원자적 합 순서에 의존하지 않는지 두 번 실행 비교.

