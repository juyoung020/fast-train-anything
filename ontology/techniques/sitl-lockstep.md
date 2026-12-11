# PX4 SITL 과 lockstep(액추에이터 메시지 올 때까지 물리 대기) (`sitl-lockstep`)

- 분류: `launch-sync`
- 병목: `correctness-risk`, `host-sync`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [PegasusSimulator/PegasusSimulator](../../analyses/PegasusSimulator__PegasusSimulator.md)

- 근거: [extensions/pegasus.simulator/pegasus/simulator/logic/backends/px4_mavlink_backend.py · enable_lockstep / recv_match(blocking=needs_to_wait_for_actuator)](https://github.com/PegasusSimulator/PegasusSimulator/blob/e13dc659686b09fffb05275988b70e5dc66983da/extensions/pegasus.simulator/pegasus/simulator/logic/backends/px4_mavlink_backend.py)
- 학습에 쓰는 법: 외부 오토파일럿과 연동한 학습 데이터 수집 시 재현성 확보(속도보다 정합성 우선일 때)
- 함정: 결정성은 얻지만 시뮬 속도가 SITL 응답 속도에 묶임

