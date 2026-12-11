# 핫루프 임시 객체 재사용(가변 좌표) (`scratch-object-reuse`)

- 분류: `memory-layout`
- 병목: `memory-bandwidth`, `memory-capacity`, `python-overhead`
- 사용 저장소: 2개

다른 이름: GIL 해제 후 동시 호출마다 스크래치 버퍼를 풀에서 빌려 쓰고 반납(정상 상태 무할당) / 핫루프 임시 객체 재사용(가변 좌표)

## 사례

### [openrocket/openrocket](../../analyses/openrocket__openrocket.md)

- 근거: [core/src/main/java/info/openrocket/core/simulation/AbstractRKSimulationStepper.java · mutableCoordA/mutableCoordB/mutableCoordC](https://github.com/openrocket/openrocket/blob/e91a3a29f004c9a56726038ccfac1aec56df2885/core/src/main/java/info/openrocket/core/simulation/AbstractRKSimulationStepper.java), [core/src/main/java/info/openrocket/core/simulation/RK6SimulationStepper.java · step (addScaled 체인 후 toImmutable)](https://github.com/openrocket/openrocket/blob/e91a3a29f004c9a56726038ccfac1aec56df2885/core/src/main/java/info/openrocket/core/simulation/RK6SimulationStepper.java)
- 학습에 쓰는 법: JVM·Python 시뮬에서 스텝 안 작은 벡터 할당을 미리 만든 가변 버퍼로 바꾸면 GC 압력이 준다(추정).
- 함정: 여전히 단계마다 status.clone()과 toImmutable() 할당이 남아 있어 효과가 부분적

### [pybamm-team/PyBaMM](../../analyses/pybamm-team__PyBaMM.md)

- 근거: [packages/pybamm-rust/pybamm-python/src/scratch_pool.rs · scratch pool](https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm-rust/pybamm-python/src/scratch_pool.rs)
- 학습에 쓰는 법: 멀티스레드 환경 스텝에서 스레드별 작업 버퍼를 재사용

```
/// A call takes an item from the pool, or makes one when the pool is empty or locked
/// by another call, and returns it afterwards, so a steady-state call does not allocate.
```

