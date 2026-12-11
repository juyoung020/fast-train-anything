# PineTreeLabs/archimedes 분석

- 저장소: https://github.com/PineTreeLabs/archimedes (GPL-3.0, 162★), 읽은 커밋 `5a5b82dc`
- 관련도: core(모델 기반 제어·시스템 식별·임베디드 배포 쪽). GPU 대량 병렬은 없음.

## 개요
NumPy 문법으로 쓴 순수 함수를 CasADi 기호 배열로 추적해 C++ 계산 그래프로 만들고, 그 그래프 위에서 자동미분(희소, 전진/역방향), SUNDIALS ODE, 근 찾기, 최적화(IPOPT·자체 LM·OSQP QP)를 조합한다. 마지막에 같은 그래프를 malloc 없는 C로 생성해 STM32/Arduino에 올린다(F-16 HIL, 모터 제어, IMU 필터 튜토리얼).

## 속도 주장
| 주장 | 출처 | 수치 |
|---|---|---|
| 계산 그래프를 컴파일된 C++에서 효율적으로 실행 | README.md | 수치 없음 |
| 작은 함수는 NumPy↔CasADi 변환 오버헤드 때문에 이득이 없을 수 있음 | docs/source/under-the-hood.md | 수치 없음 |
| scan은 루프 길이와 무관한 고정 크기 그래프라 긴 루프에서 효율적 | _control_flow.py docstring | 수치 없음 |

## 기법
1. **함수 전체 추적 + 모양·dtype·정적 인자 키 캐시** (`jit-whole-step`, `static-args-recompile-guard`): `FunctionCache._specialize` 가 (인자 모양/dtype, 정적 인자 값) 튜플을 키로 CasADi Function을 캐시한다. 문서도 "가능한 한 많은 프로그램을 하나의 compile에 넣으라"고 권한다. 함정: 해시가 안 되는 정적 인자는 `str()` 로 키를 만든다.
2. **SX 대 MX** (`scalar-expression-graph-sx`): 스칼라 위주 RHS는 SX(원소마다 기호)로 빠르게 만들고, 보간·ODE·최적화 노드가 필요한 바깥 함수는 MX로 만든다.
3. **scan = fold 노드** (`scan-fold-constant-graph`)
   ```python
   # scan_func = specialized_func.func.mapaccum(length, {"base": unroll})
   scan_func = specialized_func.func.fold(length)
   ```
   - 지평선이 길어져도 그래프 크기가 고정된다. PEM(칼만 필터 롤아웃)이 이 방식을 쓴다.
4. **vmap은 사실 직렬 scan** (`vmap-batching`, 반면교사): 배치 축을 ravel한 뒤 scan으로 돈다. 병렬 처리량 이득은 없다.
5. **솔버를 그래프에 내장** (`embed-solver-in-graph`): `integrator(method="cvodes")`, `interpolant(linear|bspline)`.
6. **희소 AD 방향 자동 선택** (`sparse-ad-mode-selection`): `jac/grad/hess/jvp/vjp`.
7. **C 코드 생성** (`graph-to-c-static-workspace`): `func_init/func_step` 과 arg/res/work 구조체를 만든다. `_Static_assert` 로 구조체가 연속인지 검사하고, `float_type` 으로 float32 코드도 생성할 수 있다.
8. **LM: 무제약 촐레스키 먼저, 경계를 넘을 때만 OSQP를 웜스타트** (`lm-unconstrained-first-qp-fallback`).
9. **칼만 혁신 기반 PEM** (`pem-kalman-residual-sysid`): EKF/UKF 스텝을 scan으로 돌려 나온 혁신 e를 잔차로 쓰고 LM/BFGS/IPOPT로 푼다.
10. **hp 적응 격자** (`hp-mesh-refinement`, experimental coco): 구간 중점 잔차가 큰 곳만 쪼갠다.

학습에 쓰는 법: sim-to-real 파라미터 보정(PEM), 트림·선형화로 만든 기준 제어기, 정책·필터를 MCU용 C로 배포.

## 검증·측정
- F-16 교과서 검증값·트림·선형화 행렬 대조(`docs/source/tutorials/f16/test_f16.py`).
- 생성 C 파일은 골든 fixture와 비교(`test/codegen`).
- CI에서 pytest+coverage, mypy, ruff를 돌린다. 성능 벤치마크는 없다.

## 반면교사
- `vmap` 이라는 이름과 달리 실행은 직렬이다.
- 성능을 주장하면서 측정 수치가 없다.

## 출처
- https://github.com/PineTreeLabs/archimedes/blob/5a5b82dc3ee82547c58667f68179136a9d0e2914/src/archimedes/_core/_function/_compile.py
- https://github.com/PineTreeLabs/archimedes/blob/5a5b82dc3ee82547c58667f68179136a9d0e2914/src/archimedes/_core/_function/_control_flow.py
- https://github.com/PineTreeLabs/archimedes/blob/5a5b82dc3ee82547c58667f68179136a9d0e2914/src/archimedes/_core/_codegen/_templates/c_api.c.j2
- https://github.com/PineTreeLabs/archimedes/blob/5a5b82dc3ee82547c58667f68179136a9d0e2914/src/archimedes/optimize/_lm.py
- https://github.com/PineTreeLabs/archimedes/blob/5a5b82dc3ee82547c58667f68179136a9d0e2914/src/archimedes/sysid/_pem.py
- https://github.com/PineTreeLabs/archimedes/blob/5a5b82dc3ee82547c58667f68179136a9d0e2914/docs/source/under-the-hood.md
