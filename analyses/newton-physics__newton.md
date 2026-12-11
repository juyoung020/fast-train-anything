# newton-physics/newton — Warp 기반 GPU 물리엔진 모음

## 개요
공통 Model/State/SolverBase 위 MuJoCo Warp·Kamino·Steel·VBD·MPM·Style3D·Featherstone·XPBD·Semi-Implicit. 강체 속도는 MJWarp 몫. 이 저장소 고유 가치는 접촉 축약과 성능 가이드.

## 속도 주장
저장소 안에 수치 없음.

## 기법
1. **접촉 축약** (`geometry/contact_reduction*.py`): (a) 법선 구간(정12면체 면) × 6개 2D 방향 극점 → 지지 다각형, (b) 구간별 최대 깊이, (c) 가상 복셀별 최대 깊이. mesh-mesh(SDF)는 `(shape_a, shape_b, bin_id)` 키 해시테이블(`GlobalContactReducer`). 상수는 `wp.static`.
2. **float_flip + atomic_max**: 부호 비트로 마스크를 만들어 float→순서 보존 uint, (깊이|인덱스) uint64 → `atomic_max` 1번이 argmax. 선읽기 비교 후에만 원자(경합 감소).
3. **성능 가이드** (`docs/guide/performance.rst`): 결과 보존 vs 결과 변경 분리, 기준 run, NaN·overflow·정확도 확인, 워밍업→sync→배치→sync, 내부 호스트 타이머 금지, 단위 구분, Nsight Systems → Compute(노드 추적 분리).
4. **CI**: AWS GPU에서 PR마다 ASV.

## 출처
- https://github.com/newton-physics/newton/blob/97fed3200ac90944a790de47b5daa90cb8c784bc/newton/_src/geometry/contact_reduction.py
- https://github.com/newton-physics/newton/blob/97fed3200ac90944a790de47b5daa90cb8c784bc/newton/_src/geometry/contact_reduction_global.py
- https://github.com/newton-physics/newton/blob/97fed3200ac90944a790de47b5daa90cb8c784bc/docs/guide/performance.rst
- https://github.com/newton-physics/newton/blob/97fed3200ac90944a790de47b5daa90cb8c784bc/asv/benchmarks/simulation/bench_mujoco.py
