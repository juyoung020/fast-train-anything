# 장벽 초기값 mu_init 을 낮춰 좋은 초기 추정에서 출발 (`solver-warm-start`)

- 분류: `warm-start-continuation`
- 병목: `iteration-count`, `tail-latency`
- 사용 저장소: 5개 · 씨앗 목록에 없는 새 기법

다른 이름: MPC 지평선 순환(rotate_vec_left, replaceStageCircular)으로 이전 해 재사용 / SNOPT Hot start(restartDict)로 기저·헤시안 재사용 / 능동집합 WLS 제어 할당에 이전 해(u_guess)·작업집합(W_init) 웜스타트 + 반복 상한 imax / 이전 해를 결과 구조체에 담아 다음 풀이의 초기값으로 사용 / 장벽 초기값 mu_init 을 낮춰 좋은 초기 추정에서 출발

## 사례

### [Simple-Robotics/aligator](../../analyses/Simple-Robotics__aligator.md)

- 근거: [include/aligator/utils/mpc-util.hpp · rotate_vec_left](https://github.com/Simple-Robotics/aligator/blob/124457545837ca2e7647a88e4e238bd7c11abc5f/include/aligator/utils/mpc-util.hpp), [include/aligator/core/traj-opt-problem.hpp · replaceStageCircular](https://github.com/Simple-Robotics/aligator/blob/124457545837ca2e7647a88e4e238bd7c11abc5f/include/aligator/core/traj-opt-problem.hpp)
- 학습에 쓰는 법: 연속 제어 스텝마다 해를 한 칸 밀어 초기값으로 써 MPC 반복 수를 줄인다

### [jgillis/fatrop_demo](../../analyses/jgillis__fatrop_demo.md)

- 근거: [fatrop_nlpsol.py · options["fatrop"] = {"mu_init": 0.1}](https://github.com/jgillis/fatrop_demo/blob/30a3bbb78bc451bc54b70c2b10a9917cf93afc50/fatrop_nlpsol.py)
- 학습에 쓰는 법: 연속된 MPC/궤적 풀이에서 이전 해를 초기값으로 줄 때 내부점 장벽도 작게 시작해 반복 수를 줄인다.
- 함정: 초기 추정이 나쁠 때 mu_init 을 낮추면 오히려 경계에 붙어 수렴이 느려질 수 있다(추정)

### [mdolab/pyoptsparse](../../analyses/mdolab__pyoptsparse.md)

- 근거: [pyoptsparse/pySNOPT/pySNOPT.py · __call__ (Start Cold/Hot, restartDict)](https://github.com/mdolab/pyoptsparse/blob/bf14b60153468391c560cabf777c4097745aa7c0/pyoptsparse/pySNOPT/pySNOPT.py)
- 학습에 쓰는 법: MPC·연속 최적화에서 직전 해의 작업 집합·헤시안을 재사용.
- 함정: Start=Hot 인데 restartDict 가 없으면 오류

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

