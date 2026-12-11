# WIAS-PDELib/VoronoiFVM.jl — Voronoi 유한체적 다물리 PDE (relevance: core)

## 개요
사용자는 노드(저장·반응·소스)와 엣지(플럭스)의 국소 물리 함수만 쓴다. 나머지는 패키지가 맡는다: ForwardDiff로 국소 Jacobian을 구해 희소 행렬(ExtendableSparse)에 조립하고, Newton, 적응 시간 스텝, 파라미터 임베딩으로 푼다. 속도 수치는 없다.

## 기법
1. **색칠 파티션 병렬 조립** (`vfvm_assembly.jl`): 같은 색 파티션끼리만 `Threads.@threads`로 동시에 조립하므로 원자연산이 필요 없다. 엣지는 양 끝 DOF를 함께 갱신해서 노드 루프의 색칠 불변식을 쓸 수 없고, 따로 처리한다.
2. **할당 수 진단**: 조립 루프 전체를 `@allocations`로 감싸 측정한다. 희소 패턴이 아직 자라는 중이거나, 할당 수가 셀 수의 절반보다 적으면(병렬 고정비) 무시한다. 사용자 물리 함수의 타입 불안정을 잡아내는 장치다.
3. **국소 AD + 희소 조립**: `ResJacEvaluator`가 국소 Dual로 잔차와 Jacobian을 한 번에 구한다. 전역 generic operator는 `AutoSparse(AutoForwardDiff())`에 희소성 탐지와 그리디 색칠을 붙여 처리한다.
4. **분해와 전처리 재사용**: `factorize_every_newtonstep=false`면 한 시간 스텝 안의 Newton 반복은 기존 분해를 재사용하고, `factorize_every_timestep=i`면 i 스텝마다 새로 분해한다. `LinearSolve`의 `reinit!(...; reuse_precs)`를 쓴다.
5. **적응 스텝과 연속법**: 성공하면 Δt를 ×1.2, 실패하면 ×0.5로 바꾼다. 기준은 갱신 크기(Δu_opt)다. 감쇠는 d0=1에서 ×1.2씩 키운다. 실패하면 예외를 잡아 스텝을 줄이고 다시 시도한다.
6. **종료 조건**: abstol, reltol(첫 갱신 대비)과 함께 반올림 정체(tol_round가 max_round번 연속)로 끝낸다.
7. **이력 계측**: 선형계 설정 시간, 풀이 시간, 분해 횟수, 선형 반복 수를 기록한다.

## 학습에 쓰는 법
- 산포 조립이 있는 환경 커널은 색칠로 원자연산을 없앤다.
- JIT 언어 환경에서는 스텝당 할당 0을 자동 측정 계약으로 둔다.
- 암시적 적분은 분해를 여러 스텝에 걸쳐 재사용한다.
- 어려운 해는 파라미터 임베딩(커리큘럼 같은 연속법)으로 접근한다.

## 출처
- https://github.com/WIAS-PDELib/VoronoiFVM.jl/blob/0e89c506fe5e16a9313599b26735a85ffc9e140e/src/vfvm_assembly.jl
- https://github.com/WIAS-PDELib/VoronoiFVM.jl/blob/0e89c506fe5e16a9313599b26735a85ffc9e140e/src/vfvm_solvercontrol.jl
- https://github.com/WIAS-PDELib/VoronoiFVM.jl/blob/0e89c506fe5e16a9313599b26735a85ffc9e140e/src/vfvm_linsolve.jl
- https://github.com/WIAS-PDELib/VoronoiFVM.jl/blob/0e89c506fe5e16a9313599b26735a85ffc9e140e/src/vfvm_system.jl
