# nasa/cea 분석

- 저장소: https://github.com/nasa/cea
- 분석 커밋: `62ecfcc64ce9b87461417c42b0aef437a77864eb`
- 관련도: `core`
- 분야: `propulsion-thermo`, `rocketry`, `math-optimization`

## 요약

NASA의 고전 화학평형 해석 코드 CEA를 현대 Fortran 2008 라이브러리와 C/Cython/Python/MATLAB/Excel API로 전면 재구현한 저장소이다. 수백~2,000여 종의 화학평형 자유에너지 최소화 문제를 원소 공간 크기의 소형 뉴턴 계로 축소하고, 워크스페이스·웜스타트 시드 재사용, 미분 가능한 시그모이드 게이트, 단일 분해 다중 우변 암시적 미분 등 수치 최적화 핵심 기법을 담고 있다.

## 핵심 성능 기법

### 1. 원소 공간 축소 뉴턴 풀이 (`reduced-element-space-newton`)
- 근거: [`source/equilibrium.f90`](https://github.com/nasa/cea/blob/62ecfcc64ce9b87461417c42b0aef437a77864eb/source/equilibrium.f90) (`EqSolver_assemble_matrix`, `EqSolver_solve`)
- 모든 기체 화학종의 농도 변화량 Δln(n_j)를 원소 라그랑주 승수 π_i, 총 몰수, 온도 변화량으로 해석적 소거해, 선형계 크기를 전체 화학종 수 대신 `원소 수 + 활성 응축상 수 + 상태 제약 수`로 축소한다. 사전 할당된 `soln%G` 버퍼의 부분 슬라이스(`:num_eqn, :num_eqn+1`)를 인플레이스 재사용한다.

### 2. 웜스타트 시드 보존 및 비수렴 시 롤백 (`warm-start-seed-rollback`)
- 근거: [`source/equilibrium.f90`](https://github.com/nasa/cea/blob/62ecfcc64ce9b87461417c42b0aef437a77864eb/source/equilibrium.f90) (`EqSolver_solve`, `EqSolution_save_seed`, `EqSolution_restore_seed`), [`source/rocket.f90`](https://github.com/nasa/cea/blob/62ecfcc64ce9b87461417c42b0aef437a77864eb/source/rocket.f90) (`RocketSolution`)
- `EqSolution` 객체를 스윕·로켓 노즐 스테이션 간 재사용하되, 직전 풀이가 실패하면 저장해 둔 마지막 안정 시드(`T_seed`, `n_seed`, `nj_seed`, `is_active_seed`)로 자동 복원하고 임시 스텝 이력만 초기화(`EqSolution_reset_iteration_state`)한다.

### 3. 매끄러운 로그 농도 시그모이드 게이트 (`smooth-log-concentration-gating`) & 단일 분해 다중 우변 암시적 미분 (`factor-apply-split`)
- 근거: [`source/equilibrium.f90`](https://github.com/nasa/cea/blob/62ecfcc64ce9b87461417c42b0aef437a77864eb/source/equilibrium.f90) (`sigmoid_stable`, `compute_nj_effective`, `EqDerivatives_compute_derivatives`, `solve_multiple_rhs`)
- `smooth_truncation` 옵션으로 미량 화학종 하드 절단을 오버플로 없는 시그모이드 게이트로 대체하고 `g'/g = (1-g)/width` 해석 극한식으로 언더플로 NaN을 방지한다. 수렴 후 `J*du/dx = -Rx`를 스케일 부분 피벗팅 단일 LU 분해(`solve_multiple_rhs`)로 풀어 모든 입력 방향의 전미분을 한 번에 얻는다.

### 4. 로그 공간 해석적 감쇠 뉴턴 (`log-space-damped-newton`)
- 근거: [`source/equilibrium.f90`](https://github.com/nasa/cea/blob/62ecfcc64ce9b87461417c42b0aef437a77864eb/source/equilibrium.f90) (`EqSolver_compute_damped_update_factor`)
- 농도·온도·총 몰수를 로그 공간에서 갱신하고 `lambda = min(1, lambda1, lambda2)` 감쇠 계수로 급격한 도약을 억제해 추가 백트래킹 평가 없이 양수성과 안정성을 유지한다.

### 5. Horner 형식 `elemental` 열역학 피팅 (`horner-elemental-thermo-fit`) & 사전 컴파일 이진 DB (`precompiled-binary-thermo-db`)
- 근거: [`source/fits.f90`](https://github.com/nasa/cea/blob/62ecfcc64ce9b87461417c42b0aef437a77864eb/source/fits.f90) (`calc_cp`, `calc_enthalpy`, `calc_gibbs_energy`), [`source/database_compile.f90`](https://github.com/nasa/cea/blob/62ecfcc64ce9b87461417c42b0aef437a77864eb/source/database_compile.f90) (`compile_thermo_database`, `compile_transport_database`)
- 9계수 열역학 다항식을 거듭제곱 없이 공유 `logT`를 받는 `elemental` Horner 식으로 계산하며, 2,000여 종 ASCII DB를 빌드 시 `thermo.lib`/`trans.lib` 이진 파일로 사전 컴파일한다.

## 검증 및 반면교사

- 검증: [`source/bind/python/tests/test_rp1311_samples.py`](https://github.com/nasa/cea/blob/62ecfcc64ce9b87461417c42b0aef437a77864eb/source/bind/python/tests/test_rp1311_samples.py)(NASA RP-1311 표준 예제 `rel=1e-5` 대조), [`source/bind/python/tests/test_reuse_solution.py`](https://github.com/nasa/cea/blob/62ecfcc64ce9b87461417c42b0aef437a77864eb/source/bind/python/tests/test_reuse_solution.py)(솔루션 재사용 일관성 `rtol=1e-6`), `EqDerivatives_check_closure_defect` 잔차 검사 및 유한차분 대조 내장.
- 반면교사:
  1. [`source/mixture.f90`](https://github.com/nasa/cea/blob/62ecfcc64ce9b87461417c42b0aef437a77864eb/source/mixture.f90) `mixture_calc_thermo`는 화학종마다 5개 물성 함수를 개별 호출해 온도 구간 탐색과 `calc_cp`/`calc_enthalpy`/`log(T)` 계산을 중복 수행한다(코드 내 `TODO`로도 기록).
  2. [`source/equilibrium.f90`](https://github.com/nasa/cea/blob/62ecfcc64ce9b87461417c42b0aef437a77864eb/source/equilibrium.f90) `gauss`와 `solve_multiple_rhs`는 열 우선(column-major) Fortran 배열을 행 방향 내부 루프로 소거한다.
