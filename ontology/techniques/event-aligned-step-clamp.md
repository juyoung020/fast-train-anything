# 다음 이벤트 시각에 스텝 끝을 맞추기 (`event-aligned-step-clamp`)

- 분류: `divergence`
- 병목: `correctness-risk`, `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [openrocket/openrocket](../../analyses/openrocket__openrocket.md)

- 근거: [core/src/main/java/info/openrocket/core/simulation/BasicEventSimulationEngine.java · simulateLoop (maxStepTime = nextEvent.getTime() - t)](https://github.com/openrocket/openrocket/blob/e91a3a29f004c9a56726038ccfac1aec56df2885/core/src/main/java/info/openrocket/core/simulation/BasicEventSimulationEngine.java), [core/src/main/java/info/openrocket/core/simulation/AbstractRKSimulationStepper.java · computeTimeStep (minTimeStep = timeStep/20 스냅)](https://github.com/openrocket/openrocket/blob/e91a3a29f004c9a56726038ccfac1aec56df2885/core/src/main/java/info/openrocket/core/simulation/AbstractRKSimulationStepper.java)
- 학습에 쓰는 법: 단계 분리·낙하산 전개 같은 이산 사건이 있는 환경에서 이벤트 큐로 스텝 경계를 맞추면 근 찾기 반복 없이 사건 시각 오차를 줄인다.
- 함정: dt/20 보다 가까우면 이벤트 시각으로 스냅, 너무 작은 dt는 거꾸로 키워 이벤트를 살짝 지나칠 수 있음(코드 주석에 명시)

