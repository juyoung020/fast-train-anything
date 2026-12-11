# stack-of-tasks/pinocchio

commit `eed988227087a876e9c4a1af008e0fd5720a1093` · BSD-2 · C++ (Eigen, coal) · relevance: core

## 개요
강체 다물체 동역학(RNEA, ABA, CRBA, 접촉·임펄스 동역학)과 그 해석적 미분을 구현한 C++ 템플릿 라이브러리. crocoddyl·aligator 같은 궤적 최적화 라이브러리의 동역학 기반이다. 속도는 (1) 관절 타입 컴파일 시점 디스패치, (2) 운동학 트리 희소성, (3) 해석적 미분, (4) CppADCodeGen 코드 생성, (5) OpenMP 배치 풀, (6) ADMM 접촉 풀이의 수렴 가속에서 나온다.

## 속도 주장
| 출처 | 조건 | 값 |
|---|---|---|
| README.md "Performances" | i7 2.4 GHz 노트북, 여러 로봇 | 그림만(doc/images/pinocchio-performances.png), 표 없음 |
| README.md | 코드 생성 | 외부 논문 hal-01866228 참조 |

## 기법

### 1. 관절 타입 컴파일 시점 디스패치 (compile-time-branching)
- 병목: 관절별 타입 분기·가상 호출.
- 위치: `include/pinocchio/src/algorithm/aba.hxx` `AbaWorldConventionForwardStep1` 이 `fusion::JointUnaryVisitorBase` 를 상속, `algo<JointModel>` 이 관절 타입별로 인스턴스화.
```cpp
template<typename JointModel>
static void algo(const JointModelBase<JointModel> & jmodel, JointDataBase<...> & jdata, ...)
{ jmodel.calc(jdata.derived(), q.derived(), v.derived()); ... }
```
- 효과: 각 관절의 calc·운동 부분공간 S가 고정 크기 Eigen 블록으로 펼쳐짐(README "unroll most of the computations directly at compile time").
- 학습에 쓰는 법: 시뮬 스텝 안 개체 종류 분기를 템플릿/static 인자로 옮긴다.

### 2. 운동학 트리 희소성 (kinematic-tree-sparsity, 새 기법)
- 위치: `include/pinocchio/src/algorithm/cholesky.hxx` 가 `nvSubtree_fromRow`, `parents_fromRow` 로 조상 사슬만 순회.
```cpp
for (int j = model.nv - 1; j >= 0; --j) {
  const int NVT = data.nvSubtree_fromRow[(size_t)j] - 1;
  for (int _i = data.parents_fromRow[(size_t)j]; _i >= 0; _i = data.parents_fromRow[(size_t)_i])
```
- 효과: 밀집 Cholesky 대신 트리 깊이에 비례하는 비용. 역행렬 곱(Minv)도 같은 구조.

### 3. 해석적 미분 (analytical-rbd-derivatives, 새 기법)
- `aba-derivatives.hpp`, `rnea-derivatives.hpp`, `rnea-second-order-derivatives.hpp`, `constrained-dynamics-derivatives.hpp`. 순방향에서 미분용 중간값을 저장(`data.oh[i] = data.oYcrb[i] * ov; // necessary for ABA derivatives`).
- 학습에 쓰는 법: 미분 가능 시뮬, iLQR/DDP, 모델 기반 RL 의 야코비안을 유한차분 대신 해석식으로.

### 4. AD 테이프 → C 코드 생성 → 컴파일 라이브러리 (ad-tape-codegen-compiled-lib, 새 기법)
- 위치: `include/pinocchio/src/codegen/cppadcg/algorithm/code-generator-base.hxx` `compileLib(gcc, "-Ofast")`, `existLib`, `loadLib`; `benchmark/timings-cppad-jit.cpp` 는 CppAD JIT(toJIT)와 CppADCodeGen(toBIN)을 비교.
- 함정: `-Ofast` 기본값이라 참조와 비트 일치 안 될 수 있음. 라이브러리 존재하면 재사용하므로 모델 변경 시 캐시 무효화 주의(추정).

### 5. 스레드별 Model/Data 풀 + OpenMP (per-thread-model-data-pool, 새 기법)
- 위치: `include/pinocchio/src/algorithm/parallel/aba.hxx` `abaInParallel`, `rneaInParallel`; 충돌도 `collision/parallel/`.
```cpp
#pragma omp parallel for schedule(static) // same computational cost for all threads
for (i = 0; i < batch_size; i++) {
  Data & data = datas[(size_t)omp_get_thread_num()];
  res.col(i) = aba(model, data, q.col(i), v.col(i), tau.col(i), Convention::WORLD); }
```
- 학습에 쓰는 법: CPU 벡터 환경에서 스레드 로컬 작업공간을 미리 할당하고 배치를 열 단위로 나눈다.

### 6. ADMM 접촉 풀이 수렴 가속 (anderson-acceleration, adaptive-penalty-update, solver-warm-start — 새 기법)
- 위치: `include/pinocchio/src/algorithm/solvers/admm-solver.hxx`.
  - Anderson 가속: `anderson_history.fit(); getAcceleratedIterates(...)`, 원시 실현가능성이 나빠지면 이력 clear 후 가속 전 반복 사용.
  - rho 갱신 규칙: 스펙트럼(Delassus 최대·최소 고유값, Lanczos로 계산), OSQP식, 선형. `rho_min_update_frequency` 로 재분해 빈도 제한.
  - 웜스타트: 결과 구조체의 이전 해, 고유값 추정치 `has_value()` 캐시.
- 학습에 쓰는 법: 접촉 많은 RL 환경의 스텝 시간 대부분이 반복 풀이라면 가속·웜스타트·적응 벌점으로 반복 수를 줄인다.

### 7. 측정 위생 (pin-threads-same-core-type, 새 기법)
- `benchmark/README.md`: P/E 코어 혼합 CPU에서는 같은 코어 종류에만, 코어당 스레드 1개. google benchmark `--benchmark_repetitions`.

## 검증·측정 방법
- `unittest/finite-differences.cpp`: 해석 미분 vs 유한차분.
- `unittest/parallel-aba.cpp`: 병렬 vs 순차.
- `unittest/cppadcg/*.cpp`: 생성 코드 vs 원 알고리즘.
- Tracy 프로파일 존(`PINOCCHIO_TRACY_ZONE_SCOPED_N`)이 솔버에 박혀 있음.

## 반면교사
- 하이브리드 CPU에서 스레드 고정 없이 병렬 측정하면 틀린 결과(README가 직접 경고).

## 출처
- https://github.com/stack-of-tasks/pinocchio/blob/eed988227087a876e9c4a1af008e0fd5720a1093/include/pinocchio/src/algorithm/aba.hxx
- https://github.com/stack-of-tasks/pinocchio/blob/eed988227087a876e9c4a1af008e0fd5720a1093/include/pinocchio/src/algorithm/cholesky.hxx
- https://github.com/stack-of-tasks/pinocchio/blob/eed988227087a876e9c4a1af008e0fd5720a1093/include/pinocchio/src/algorithm/parallel/aba.hxx
- https://github.com/stack-of-tasks/pinocchio/blob/eed988227087a876e9c4a1af008e0fd5720a1093/include/pinocchio/src/algorithm/solvers/admm-solver.hxx
- https://github.com/stack-of-tasks/pinocchio/blob/eed988227087a876e9c4a1af008e0fd5720a1093/include/pinocchio/src/codegen/cppadcg/algorithm/code-generator-base.hxx
- https://github.com/stack-of-tasks/pinocchio/blob/eed988227087a876e9c4a1af008e0fd5720a1093/benchmark/README.md
- https://github.com/stack-of-tasks/pinocchio/blob/eed988227087a876e9c4a1af008e0fd5720a1093/benchmark/timings-cppad-jit.cpp
