# 실행 중 작업에 설정 파일·데몬으로 추적을 원격 촉발 (`on-demand-trace-trigger`)

- 분류: `diagnose`
- 병목: `developer-time`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [pytorch/kineto](../../analyses/pytorch__kineto.md)

- 근거: [libkineto/src/Config.cpp · kDefaultOnDemandConfigUpdateIntervalSecs](https://github.com/pytorch/kineto/blob/ae1f4eb2db483b0e31952566d6b834f339501dcf/libkineto/src/Config.cpp), [libkineto/src/ConfigLoader.cpp · ConfigLoader](https://github.com/pytorch/kineto/blob/ae1f4eb2db483b0e31952566d6b834f339501dcf/libkineto/src/ConfigLoader.cpp)
- 학습에 쓰는 법: 몇 시간 도는 RL 학습을 재시작하지 않고 문제가 보이는 시점에 트레이스만 잡는다
- 함정: 기본 5초 주기 폴링이라 즉시 시작이 아님

