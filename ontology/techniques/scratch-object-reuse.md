# 핫루프 임시 객체 재사용(가변 좌표) (`scratch-object-reuse`)

- 분류: `memory-layout`
- 병목: `memory-bandwidth`, `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [openrocket/openrocket](../../analyses/openrocket__openrocket.md)

- 근거: [core/src/main/java/info/openrocket/core/simulation/AbstractRKSimulationStepper.java · mutableCoordA/mutableCoordB/mutableCoordC](https://github.com/openrocket/openrocket/blob/e91a3a29f004c9a56726038ccfac1aec56df2885/core/src/main/java/info/openrocket/core/simulation/AbstractRKSimulationStepper.java), [core/src/main/java/info/openrocket/core/simulation/RK6SimulationStepper.java · step (addScaled 체인 후 toImmutable)](https://github.com/openrocket/openrocket/blob/e91a3a29f004c9a56726038ccfac1aec56df2885/core/src/main/java/info/openrocket/core/simulation/RK6SimulationStepper.java)
- 학습에 쓰는 법: JVM·Python 시뮬에서 스텝 안 작은 벡터 할당을 미리 만든 가변 버퍼로 바꾸면 GC 압력이 준다(추정).
- 함정: 여전히 단계마다 status.clone()과 toImmutable() 할당이 남아 있어 효과가 부분적

