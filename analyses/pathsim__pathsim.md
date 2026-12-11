# pathsim/pathsim

## 개요
Simulink 같은 블록선도 패러다임의 순수 파이썬 시뮬레이터. 그래프 분석으로 DAG/루프 분리, Anderson 가속 대수 루프 풀이, 다양한 적응·암시적 솔버, 이벤트·체크포인트. relevance: partial.

## 속도 주장
없음.

## 기법
1. **DAG 레벨 스케줄** (dag-level-scheduling, 신규) — `utils/graph.py` `_assemble`.
2. **Anderson 가속** (anderson-acceleration) — `optim/booster.py` `ConnectionBooster`, `optim/anderson.py` lstsq 기반 혼합.
3. **적응 ESDIRK/RK** (adaptive-esdirk-error-control, 신규).
4. **체크포인트 복원** (step-checkpoint-restart) — `simulation.py`.

## 출처
- https://github.com/pathsim/pathsim/blob/5a76293c7ab3fac14528721a823ecdfb659b6177/src/pathsim/utils/graph.py
- https://github.com/pathsim/pathsim/blob/5a76293c7ab3fac14528721a823ecdfb659b6177/src/pathsim/optim/booster.py
- https://github.com/pathsim/pathsim/blob/5a76293c7ab3fac14528721a823ecdfb659b6177/src/pathsim/optim/anderson.py
- https://github.com/pathsim/pathsim/blob/5a76293c7ab3fac14528721a823ecdfb659b6177/src/pathsim/simulation.py
