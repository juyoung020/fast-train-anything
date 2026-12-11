# iamaisim/ProjectAirSim 분석 (relevance: partial)
AirSim 후속 시뮬(Unreal/Unity + C++ core_sim). 커밋 `ae98660`. 속도 수치 없음.

## 기법
1. **Steppable 클록** `core_sim/src/clock.cpp::SteppableClock` — 외부 스텝(`ContinueForNBaseSteps`, `ContinueUntilSimTime`)과 실시간 클록 분리. 학습 lockstep.
2. **sleep+spin 주기 실행기** `ScheduledExecutor::SleepFor` — 1 ms 전까지 sleep, 나머지 yield 스핀.
3. **물리 충실도 교체** `physics/` fast_physics(FP32 사다리꼴)·JSBSim·MATLAB·nonphysics. 충실도 커리큘럼에 사용 가능.
4. 충돌 시에만 충돌 응답.

## 반면교사
속도를 광속으로 자르는 가드는 발산을 숨김.

## 출처
- https://github.com/iamaisim/ProjectAirSim/blob/ae986603f3df84e3fba387fbd5c96c5a0a839163/core_sim/src/clock.cpp
- https://github.com/iamaisim/ProjectAirSim/blob/ae986603f3df84e3fba387fbd5c96c5a0a839163/physics/src/fast_physics.cpp
