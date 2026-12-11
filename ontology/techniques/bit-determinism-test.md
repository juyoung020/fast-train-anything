# 어느 체크포인트에서 재시작해도 비트 단위 동일 재현 (`bit-determinism-test`)

- 분류: `verification`
- 병목: `correctness-risk`
- 사용 저장소: 6개

다른 이름: CPU 단일 스레드 백엔드를 비트 기준, GPU는 허용오차 게이트 / PerformanceTest 가 끝 상태 위치·회전 해시를 출력, -validate_hash 로 일치 검사, -rs/-vs 로 매 스텝 상태 기록·대조(플랫폼 간) / 같은 장치 두 번 실행 비트 동일 / 같은 프로세스에서 고속 경로 켜고·끄고 두 번 계산해 dtype·shape·NaN 위치·바이트·NaN 부호비트까지 비교(assert_bits_equal) / 단순화 전후 잔차가 비트 동일한지 실제 모델(DFN 등)에 무작위 입력 스윕으로 검사 / 어느 체크포인트에서 재시작해도 비트 단위 동일 재현

## 사례

### [breuerpeter/nexus](../../analyses/breuerpeter__nexus.md)

- 근거: [docs/design/execution.md · ## Determinism](https://github.com/breuerpeter/nexus/blob/69cfbf86b6f87bffa21ecb9f3b1a4f5ace5a091e/docs/design/execution.md)
- 학습에 쓰는 법: RL 환경 회귀 테스트는 CPU 단일 스레드 빌드로 두 번 돌려 비트 비교하고 GPU는 허용오차로만 본다
- 함정: mujoco-warp 접촉 풀이의 float atomic 순서가 경쟁적이라 GPU 접촉 시뮬은 1 ULP 차이가 혼돈적으로 커진다
- 함정: PX4 다중 스레드 작업큐 순서 때문에 실제 PX4 SITL은 비트 재현 불가 → 기록한 액추에이터 스트림 개루프 재생으로 대체

### [jrouwe/JoltPhysics](../../analyses/jrouwe__JoltPhysics.md)

- 근거: [Docs/PerformanceTest.md · -validate_hash / -rs / -vs](https://github.com/jrouwe/JoltPhysics/blob/6c9f691d604c3395d2da896122f03f0b195684dd/Docs/PerformanceTest.md)
- 학습에 쓰는 법: 멀티스레드 시뮬의 결정성을 해시로 CI 검증

### [optiland/optiland](../../analyses/optiland__optiland.md)

- 근거: [tests/utils.py · assert_bits_equal](https://github.com/optiland/optiland/blob/0143aa7a5bbf36581db7af23af17006c96a4e812/tests/utils.py), [tests/test_trace_plan.py · 두 커널 비트 비교, 커널 선택 검사](https://github.com/optiland/optiland/blob/0143aa7a5bbf36581db7af23af17006c96a4e812/tests/test_trace_plan.py)
- 학습에 쓰는 법: 커널 최적화 회귀 테스트를 허용오차가 아닌 비트 동일로
- 함정: 컴파일 코드는 NaN 부호비트가 달라질 수 있어 ignore_nan_sign=True 를 근거와 함께만 허용
- 함정: 덧셈·곱셈 비결합성 때문에 고속 경로도 범용 코드와 같은 연산 순서를 지켜야 함, x**2 는 배열이면 x*x 스칼라면 pow(스칼라 규칙)

```
A result that is only close is not equal.
Do not change a test to accept a difference.
```

### [pybamm-team/PyBaMM](../../analyses/pybamm-team__PyBaMM.md)

- 근거: [packages/pybamm-rust/pybamm-core/tests/test_residual_bit_exactness.rs · CompiledModel::new 단순화 비트 동일성](https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm-rust/pybamm-core/tests/test_residual_bit_exactness.rs), [packages/pybamm-rust/pybamm-core/tests/proptest_tangent_fd.rs · AD 대 유한차분 property test](https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm-rust/pybamm-core/tests/proptest_tangent_fd.rs)
- 학습에 쓰는 법: 코드 생성·재작성 최적화는 원본 평가와 비트 대조, AD 는 유한차분과 property test

```
//! CompiledModel::new simplifies the rhs before compiling it; on real models that must move
//! no bits against a direct evaluation of the unsimplified DAG.
```

### [ref/google](../../analyses/ref__google.md)

- 근거: [https://arxiv.org/abs/2204.02311 · Bitwise determinism](https://github.com/ref/google/blob/0000000000000000000000000000000000000000/https://arxiv.org/abs/2204.02311)
- 학습에 쓰는 법: 디버깅·SDC 판별의 전제

### [tangency-labs/fieldcraft](../../analyses/tangency-labs__fieldcraft.md)

- 근거: [docs/manual/fluid/gpu.md · the_les_kernels_are_deterministic_on_their_device](https://github.com/tangency-labs/fieldcraft/blob/dbb53a530d0bc577d89ce1a2c39973b3c30b9151/docs/manual/fluid/gpu.md)
- 학습에 쓰는 법: GPU 환경 커널이 원자적 합 순서에 의존하지 않는지 두 번 실행 비교.

