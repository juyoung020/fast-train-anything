# 장벽 초기값 mu_init 을 낮춰 좋은 초기 추정에서 출발 (`solver-warm-start`)

- 분류: `warm-start-continuation`
- 병목: `iteration-count`, `tail-latency`
- 사용 저장소: 13개

다른 이름: MPC 지평선 순환(rotate_vec_left, replaceStageCircular)으로 이전 해 재사용 / SIMP 반복마다 이전 변위로 CG 웜 스타트, 최대 고유값 추정 power iteration 도 저장된 고유벡터에서 재시작(콜드 8회 → 웜 3회) / SNOPT Hot start(restartDict)로 기저·헤시안 재사용 / 가장 가까운 이미 푼 운전점의 해를 초기값으로 / 능동집합 WLS 제어 할당에 이전 해(u_guess)·작업집합(W_init) 웜스타트 + 반복 상한 imax / 매개변수 스윕에서 직전 평형 조성을 다음 점의 초기값으로(molesGuess) / 반경 평형 반복에서 이전 해(유선 위치)를 다음 반복 초기값으로 / 반복 압력 풀이를 직전 해로 warm start, 허용오차·초기값엔 기울기 차단 / 연속 운용점 사이 경계층 해를 이어 쓰고 필요할 때만 재초기화 / 이전 해를 결과 구조체에 담아 다음 풀이의 초기값으로 사용 / 이전 해를 다음 풀이 시작값으로(warmstart_backend_start_values) / 이전 호출의 해를 다음 nlpsol/rootfinder 초기값으로(변수별 on/off) / 장벽 초기값 mu_init 을 낮춰 좋은 초기 추정에서 출발

## 사례

### [CNCKitchen/smartInfillGenerator](../../analyses/CNCKitchen__smartInfillGenerator.md)

- 근거: [crates/filasim-core/src/mg.rs · Mg::solve_warm / refresh_lmax (LMAX_ITERS_COLD=8, LMAX_ITERS_WARM=3, eigvec)](https://github.com/CNCKitchen/smartInfillGenerator/blob/32e368c853caebdc530e6e50fc63ed5afdca7778/crates/filasim-core/src/mg.rs)
- 학습에 쓰는 법: 연속된 비슷한 문제(다음 시뮬 스텝, 다음 최적화 반복)는 직전 해·스펙트럼 추정에서 출발한다.
- 함정: power iteration 은 아래에서 접근하므로 lmax 에 1.1 안전 여유를 둔다. 과소 추정하면 체비쇼프가 발산

### [CombustionToolbox/combustion_toolbox](../../analyses/CombustionToolbox__combustion_toolbox.md)

- 근거: [+combustiontoolbox/+equilibrium/@EquilibriumSolver/equilibriumGibbs.m · molesGuess, equilibriumGuess](https://github.com/CombustionToolbox/combustion_toolbox/blob/fe1c1c68db50fbd5788c0d860366ce9357889685/+combustiontoolbox/+equilibrium/@EquilibriumSolver/equilibriumGibbs.m)
- 학습에 쓰는 법: 연속 스텝 내부 풀이를 직전 해로 시작
- 함정: 0 몰 초기값은 로그 변수에서 발산 → 하한(tolMolesGuess)으로 올림

```
molesGuess(molesGuess < obj.tolMolesGuess) = obj.tolMolesGuess;
[N, NP] = obj.equilibriumGuess(N, NP, A0_T(:, index0), muRT(index0), NatomE, index0, indexGas_0, indexIons, NG, molesGuess);
```

### [Simple-Robotics/aligator](../../analyses/Simple-Robotics__aligator.md)

- 근거: [include/aligator/utils/mpc-util.hpp · rotate_vec_left](https://github.com/Simple-Robotics/aligator/blob/124457545837ca2e7647a88e4e238bd7c11abc5f/include/aligator/utils/mpc-util.hpp), [include/aligator/core/traj-opt-problem.hpp · replaceStageCircular](https://github.com/Simple-Robotics/aligator/blob/124457545837ca2e7647a88e4e238bd7c11abc5f/include/aligator/core/traj-opt-problem.hpp)
- 학습에 쓰는 법: 연속 제어 스텝마다 해를 한 칸 밀어 초기값으로 써 MPC 반복 수를 줄인다

### [dynamicslab/hydrogym](../../analyses/dynamicslab__hydrogym.md)

- 근거: [hydrogym/jax/solvers/channel_fd.py · ChannelFD._solve_bicgstab](https://github.com/dynamicslab/hydrogym/blob/11cf5773b7c39cdf866bc8caf385a0612337ec07/hydrogym/jax/solvers/channel_fd.py)
- 학습에 쓰는 법: 스텝 간 연속인 내부 풀이(압력·접촉)를 직전 해로 시작해 반복 수 감소
- 함정: 우변 0이면 lineax BiCGStab이 0/0 NaN → where로 0 반환하는 래퍼

```
atol = lax.stop_gradient(jnp.maximum(self.cfg.pressure_tol * jnp.linalg.norm(rhs.ravel()), _EPS_TINY))
p0 = lax.stop_gradient(p0)
```

### [infiniteopt/InfiniteOpt.jl](../../analyses/infiniteopt__InfiniteOpt.jl.md)

- 근거: [src/backends.jl · warmstart_backend_start_values(backend::JuMPBackend)](https://github.com/infiniteopt/InfiniteOpt.jl/blob/127d68e7384cced3791371d5c44662a9b806eba8/src/backends.jl)
- 학습에 쓰는 법: 연속된 RL 스텝·에피소드에서 궤적 최적화 해를 이어 받아 반복 수를 줄인다.
- 함정: 모델을 고치기 전에 호출해야 한다(docstring 예시 'call before making model updates').

### [jgillis/fatrop_demo](../../analyses/jgillis__fatrop_demo.md)

- 근거: [fatrop_nlpsol.py · options["fatrop"] = {"mu_init": 0.1}](https://github.com/jgillis/fatrop_demo/blob/30a3bbb78bc451bc54b70c2b10a9917cf93afc50/fatrop_nlpsol.py)
- 학습에 쓰는 법: 연속된 MPC/궤적 풀이에서 이전 해를 초기값으로 줄 때 내부점 장벽도 작게 시작해 반복 수를 줄인다.
- 함정: 초기 추정이 나쁠 때 mu_init 을 낮추면 오히려 경계에 붙어 수렴이 느려질 수 있다(추정)

### [jxjo/Xoptfoil2](../../analyses/jxjo__Xoptfoil2.md)

- 근거: [src/fortran/xfoil_driver.f90 · run_op_points (xfoil_init_BL 규칙, reinitialize=.false.)](https://github.com/jxjo/Xoptfoil2/blob/5a10807f06662d1519bbfa1f995cc3f7f03a0016/src/fortran/xfoil_driver.f90)
- 학습에 쓰는 법: 연속 파라미터 스윕·연속 스텝의 내부 반복 풀이는 이전 해를 초기값으로 쓰고 실패·방향 전환 때만 초기화한다.

```
!   .false.   init will be done only
!             - at the first op_point
!             - when the flap angle is changed (new foil is set)
!             - when a point didn't converge
!             - when the direction of alpha or cl changes along op points
```

### [mdolab/pyoptsparse](../../analyses/mdolab__pyoptsparse.md)

- 근거: [pyoptsparse/pySNOPT/pySNOPT.py · __call__ (Start Cold/Hot, restartDict)](https://github.com/mdolab/pyoptsparse/blob/bf14b60153468391c560cabf777c4097745aa7c0/pyoptsparse/pySNOPT/pySNOPT.py)
- 학습에 쓰는 법: MPC·연속 최적화에서 직전 해의 작업 집합·헤시안을 재사용.
- 함정: Start=Hot 인데 restartDict 가 없으면 오류

### [nasa/condor](../../analyses/nasa__condor.md)

- 근거: [src/condor/solvers/casadi_warmstart_wrapper.py · CasadiWarmstartWrapperBase.update_guess](https://github.com/nasa/condor/blob/272b8d5c86e49f8fa5682433fca2d3ea6a3b3808/src/condor/solvers/casadi_warmstart_wrapper.py)
- 학습에 쓰는 법: 바깥 최적화(설계·정책)가 안쪽 풀이(트림·평형)를 반복 호출할 때 이전 해를 초기값으로 넣어 안쪽 반복 수를 줄인다.
- 함정: 변수별 플래그라 일부 변수만 웜스타트 가능. 파라미터가 크게 바뀌면 이전 해가 오히려 나쁜 초기값

```
def update_guess(self, run_p):
    x0 = self.init_var(run_p)
    if self.any_warm_start and self.last_x is not None:
        for idx, warm_start in enumerate(self.warm_start):
            if warm_start:
                x0[idx] = self.last_x[idx]
    return x0
```

### [nasa/turbo-design](../../analyses/nasa__turbo-design.md)

- 근거: [turbodesign/solve_radeq.py · adjust_streamlines](https://github.com/nasa/turbo-design/blob/4be23d16d82d7d7264821f038937ba233cac7204/turbodesign/solve_radeq.py)
- 학습에 쓰는 법: 연속된 설계점·에피소드 사이에 이전 수렴해를 초기값으로 재사용한다.

```
new_percent_streamline = interp1d(row.massflow,row.percent_hub_shroud)(massflow_fraction[1:-1])
row.percent_hub_shroud[1:-1] = new_percent_streamline
```

### [paparazzi/paparazzi](../../analyses/paparazzi__paparazzi.md)

- 근거: [sw/airborne/math/wls/wls_alloc.c · wls_alloc(WLS_p, B, u_guess, W_init, imax)](https://github.com/paparazzi/paparazzi/blob/ce78ac50bb9aeddd46d1895672ca706d53cc5207/sw/airborne/math/wls/wls_alloc.c)
- 학습에 쓰는 법: 정책 출력 뒤 제어 할당 QP를 환경 안에 둘 때 이전 스텝 해·능동집합을 재사용하고 반복 상한으로 최악 시간을 묶는다
- 함정: imax에 걸리면 최적이 아닌 해로 끝난다(실시간 보장과 맞바꿈)

```
void wls_alloc(struct WLS_t* WLS_p, float **B, float *u_guess, float *W_init, int imax) {
  if (!imax) imax = 100;
  ...
  while (iter++ < imax) {
```

### [stack-of-tasks/pinocchio](../../analyses/stack-of-tasks__pinocchio.md)

- 근거: [include/pinocchio/src/algorithm/solvers/admm-solver.hxx · // -- retrieve warmstart from results, then reset results](https://github.com/stack-of-tasks/pinocchio/blob/eed988227087a876e9c4a1af008e0fd5720a1093/include/pinocchio/src/algorithm/solvers/admm-solver.hxx), [include/pinocchio/src/algorithm/solvers/admm-solver.hxx · ws.delassus_largest_eigenvalue (has_value 캐시)](https://github.com/stack-of-tasks/pinocchio/blob/eed988227087a876e9c4a1af008e0fd5720a1093/include/pinocchio/src/algorithm/solvers/admm-solver.hxx)
- 학습에 쓰는 법: 연속 스텝 사이 접촉력·고유값 추정치를 재사용하면 시뮬 스텝당 반복 수가 줄어든다
- 함정: 접촉 집합이 바뀌면 이전 해가 오히려 나쁜 초기값이 될 수 있다(추정)

### [turbo-sim/turboflow](../../analyses/turbo-sim__turboflow.md)

- 근거: [turboflow/axial_turbine/performance_analysis.py · find_closest_operation_point](https://github.com/turbo-sim/turboflow/blob/cd4b28be47ede0922389490ee755e9b26c9fb964/turboflow/axial_turbine/performance_analysis.py), [turboflow/axial_turbine/performance_analysis.py · get_operation_point_distance](https://github.com/turbo-sim/turboflow/blob/cd4b28be47ede0922389490ee755e9b26c9fb964/turboflow/axial_turbine/performance_analysis.py)
- 학습에 쓰는 법: 연속법처럼 설정 공간을 훑는 배치(트림 테이블, 커리큘럼 초기조건 풀)에서 최근접 해를 초기값으로 쓰면 뉴턴 반복이 크게 준다
- 함정: 거리 계산이 이전 모든 점을 선형 탐색(O(n^2) 누적) — 수천 점 맵이면 KD-tree가 필요(추정)
- 함정: 각도는 90도로 나누는 등 단위별 정규화가 하드코딩

```
if key == "alpha_in":
    deviation = np.abs(value_1 - value_2) / 90
else:
    max_val = max(abs(value_1), abs(value_2), delta)
    deviation = abs(value_1 - value_2) / max_val
return np.linalg.norm(deviation_array)
```

