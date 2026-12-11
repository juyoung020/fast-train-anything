# 실시간 클록과 외부 스텝 클록(ContinueForNBaseSteps·ContinueUntilSimTime)을 분리해 학습 측이 시간을 소유 (`steppable-clock-lockstep`)

- 분류: `training-loop`
- 병목: `host-sync`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [iamaisim/ProjectAirSim](../../analyses/iamaisim__ProjectAirSim.md)

- 근거: [core_sim/src/clock.cpp · SteppableClock::ContinueForNBaseSteps, SetExternallySteppedOnly, RealTimeClock](https://github.com/iamaisim/ProjectAirSim/blob/ae986603f3df84e3fba387fbd5c96c5a0a839163/core_sim/src/clock.cpp), [client/python/example_user_scripts/clock_manual_step.py · (수동 스텝 예제)](https://github.com/iamaisim/ProjectAirSim/blob/ae986603f3df84e3fba387fbd5c96c5a0a839163/client/python/example_user_scripts/clock_manual_step.py)
- 학습에 쓰는 법: RL 학습은 steppable 클록으로 결정적 lockstep, 데모만 실시간
- 함정: 렌더 엔진 프레임과 물리 스텝이 결합돼 있으면 실시간보다 빨리 돌려도 렌더가 상한

