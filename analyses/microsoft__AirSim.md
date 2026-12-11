# microsoft/AirSim 분석

- 커밋 1ca93f6f77e4e8a39b2b241c1fe2764da4d7dd41 / 별 18.7k / C++ / relevance: partial

## 개요
언리얼 엔진 플러그인 + AirLib(C++ 헤더 라이브러리). 멀티로터 물리는 자체 `FastPhysicsEngine`, PhysicsWorld 가 3 ms 주기 비동기 스레드로 갱신. RL 학습용 고속화는 GPU 병렬이 아니라 시계 배율·렌더 끄기 수준.

## 속도 주장
수치 없음. ClockSpeed 설명만.

## 기법
1. **시계 배율/스텝 시계**: `ScalableClock`(scale=1 이면 빠른 경로), `SteppableClock`(고정 step). 문서는 빠르게 할수록 충돌 누락 경고.
2. **속도 Verlet + 쿼터니언 재정규화** (`FastPhysicsEngine.hpp`).
3. **NoDisplay**: 메인 화면 렌더 정지.
4. **충돌 시에만 응답 계산**, 접지 잠금.

## 반면교사
- `dt = clock()->updateSince(body.last_kinematics_time)` — 벽시계 경과로 dt 결정 → 부하 따라 dt 변동, 재현 불가.

## 학습에 쓰는 법
게임엔진 결합 시뮬로 RL 을 할 때: 고정 dt 락스텝, 렌더 최소화, 시계 배율은 물리 품질 확인 후. 대량 병렬이 필요하면 엔진 밖 경량 동역학으로 분리.

## 출처
- https://github.com/microsoft/AirSim/blob/1ca93f6f77e4e8a39b2b241c1fe2764da4d7dd41/AirLib/include/physics/FastPhysicsEngine.hpp
- https://github.com/microsoft/AirSim/blob/1ca93f6f77e4e8a39b2b241c1fe2764da4d7dd41/AirLib/include/common/ScalableClock.hpp
- https://github.com/microsoft/AirSim/blob/1ca93f6f77e4e8a39b2b241c1fe2764da4d7dd41/AirLib/include/physics/PhysicsWorld.hpp
- https://github.com/microsoft/AirSim/blob/1ca93f6f77e4e8a39b2b241c1fe2764da4d7dd41/docs/settings.md
