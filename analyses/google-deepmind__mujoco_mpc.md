# google-deepmind/mujoco_mpc (MJPC)

## 개요
MuJoCo 실시간 MPC. C++ CPU, 스레드 풀 병렬 롤아웃. 플래너: Predictive Sampling, CEM, iLQG, iLQS, gradient, sample_gradient, robust. relevance: partial(모델 기반 교사·탐색, CPU 병렬 롤아웃 패턴).

## 속도 주장
없음.

## 기법
1. **스레드 풀 롤아웃** (`mjpc/planners/sampling/planner.cc::Rollouts`): 작업 Schedule, `WorkerId`별 mjData(스레드 수만큼), WaitCount.
2. **partial_sort** 로 상위 후보만.
3. **시간 이동 웜스타트 + 0번 샘플 무잡음**.
4. **스플라인 정책 매개화** (`mjpc/spline`).
5. **미분 skip+보간** (`model_derivatives.cc`): `mjd_transitionFD`를 일부 시점만, 나머지 A,B,C,D 보간(병렬).
6. **병렬 라인서치** (`ilqg/planner.cc`): 로그 간격 스텝 후보를 동시 롤아웃.
7. **Riccati 역방향 + boxQP**.

## 학습에 쓰는 법
CPU 시뮬로 ES/MPC 교사를 돌릴 때 스레드별 상태 재사용, knot 매개화, 병렬 스텝 후보.

## 출처
- https://github.com/google-deepmind/mujoco_mpc/blob/ff572a21e7c2bf9fda62e1862a758da7e9a8719b/mjpc/planners/sampling/planner.cc
- https://github.com/google-deepmind/mujoco_mpc/blob/ff572a21e7c2bf9fda62e1862a758da7e9a8719b/mjpc/planners/model_derivatives.cc
- https://github.com/google-deepmind/mujoco_mpc/blob/ff572a21e7c2bf9fda62e1862a758da7e9a8719b/mjpc/planners/ilqg/planner.cc
- https://github.com/google-deepmind/mujoco_mpc/blob/ff572a21e7c2bf9fda62e1862a758da7e9a8719b/mjpc/threadpool.h
