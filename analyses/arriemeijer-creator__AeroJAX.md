# arriemeijer-creator/AeroJAX 분석

## 개요
JAX 실시간 대화형 2D 비압축 CFD(분수 스텝, RK3, WENO/제한자, LES, Brinkman 장애물) + LBM. CPU 최적화, 미분 가능. relevance: core.

## 속도 주장
| 격자 | 솔버+렌더 | 진단 포함 | 셀 갱신/s(추정) |
|---|---|---|---|
| 512×96 | ~297 FPS | ~170 FPS | 1.46e7 |
| 1024×192 | ~131 FPS | ~91 FPS | 2.58e7 |
| 2048×384 | ~37 FPS | ~31 FPS | 2.91e7 |
(laptop CPU, README.md)

## 기법
- **스텝 전체 jit + static 인자** (`solver/pure_functions/step.py` `step_pure`): 스킴·솔버·격자 종류만 static → 바뀔 때만 재컴파일.
- **고정 횟수 scan 솔버** (`pressure_solvers/multigrid_solver.py`): Jacobi·smoother·V-cycle 모두 `lax.scan`, 수렴 여부는 carry의 bool + `lax.cond`, sqrt 없는 잔차 제곱 비교. 함정: vmap 시 cond→select로 절약 사라짐(추정).
- **PID 적응 dt** (`dt_controller.py`): 발산 목표 1e-4, 적분 클램프, 배율 0.5~2, 비유한 시 절반.
- **FFT/DCT/DST 포아송** (`FFT.py`).
- **신경 연산자 압력 솔버** (`neural_operators/`, optax+vmap 학습) — 실행 중 교체.
- **솔버·렌더·지표 스레드 분리, 제로카피 공유 버퍼**.

## 검증
- Ghia LDC 비교(`validation/ldc_validator.py`). CL/CD는 정량 신뢰 불가라고 README 명시.

## 반면교사
- 진단 계산이 FPS를 크게 깎음 → 핫루프에서 지표 빈도 제한 필요.

## 출처
- https://github.com/arriemeijer-creator/AeroJAX/blob/9e4fa16d5faa7b711ed546be19afad5806562430/solver/pure_functions/step.py
- https://github.com/arriemeijer-creator/AeroJAX/blob/9e4fa16d5faa7b711ed546be19afad5806562430/pressure_solvers/multigrid_solver.py
- https://github.com/arriemeijer-creator/AeroJAX/blob/9e4fa16d5faa7b711ed546be19afad5806562430/solver/pure_functions/dt_controller.py
- https://github.com/arriemeijer-creator/AeroJAX/blob/9e4fa16d5faa7b711ed546be19afad5806562430/pressure_solvers/FFT.py
- https://github.com/arriemeijer-creator/AeroJAX/blob/9e4fa16d5faa7b711ed546be19afad5806562430/README.md
