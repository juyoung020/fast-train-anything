# RocketPy-Team/RocketPy

## 개요
로켓 6DOF 궤적 시뮬(별 1.2k, 파이썬). GPU·JIT 없음. 이벤트 처리와 몬테카를로 재현성 기법이 학습 환경 설계에 참고된다.

## 속도 주장
| 주장 | 출처 | 비고 |
|---|---|---|
| time_overshoot 가 일부 경우 실행 시간 크게 개선 | rocketpy/simulation/flight.py | 수치 없음 |

## 기법
1. **이벤트 오버슈트 + 밀집 출력 보간** — `Flight` `time_overshoot=True`이면 낙하산·센서 시점을 강제 노드로 넣지 않음, `solver.dense_output()`으로 평가.
2. **인덱스 유도 시드** — `monte_carlo.py`, 직렬/병렬 동일 결과.
3. **이어쓰기 로그** — 완료 인덱스 대조.
4. **다중 프로세스 동적 큐** — `__run_in_parallel`.
5. **보간 인덱스 bisect/searchsorted** — `mathutils/_calc/polation_1d.py`.

## 검증·측정
- 몬테카를로 관련 단위 테스트가 매우 촘촘(시드·워커 종료·완료성).

## 반면교사
- 워커별 시드(과거) → 워커 수 의존.

## 출처
- https://github.com/RocketPy-Team/RocketPy/blob/d703905101a7019ef54cc455af28d2dcff6b5dc2/rocketpy/simulation/flight.py
- https://github.com/RocketPy-Team/RocketPy/blob/d703905101a7019ef54cc455af28d2dcff6b5dc2/rocketpy/simulation/monte_carlo.py
