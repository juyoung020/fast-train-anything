# 계산 결과마다 out_of_date 플래그·serial 번호, 상류 변경 시 하류만 무효화(지연 재계산) (`dependency-tracked-cache`)

- 분류: `problem-structure`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개

## 사례

### [RobotLocomotion/drake](../../analyses/RobotLocomotion__drake.md)

- 근거: [systems/framework/cache.h · CacheEntryValue (serial number, out_of_date flag, DependencyTicket)](https://github.com/RobotLocomotion/drake/blob/b7e435642eec13fdfa17b15b1c892ede74df4c6b/systems/framework/cache.h)
- 학습에 쓰는 법: 관측·보상에 쓰는 파생량(질량행렬, 운동학)을 상태 변경 시에만 다시 계산.
- 함정: 무효화 전파 자체의 오버헤드 — 작은 시스템에선 그냥 다시 계산하는 게 빠를 수 있음

