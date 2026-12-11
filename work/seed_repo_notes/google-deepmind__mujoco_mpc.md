# google-deepmind/mujoco_mpc

- 분야: MuJoCo 기반 실시간 예측 제어(MPC)·행동 합성 / C++ CPU

## 속도 관련
- GPU 아님. CPU ThreadPool로 샘플 롤아웃을 병렬 실행하는 플래너 (`mjpc/planners/sampling/planner.cc`)
- 공개 처리량 비교 수치 없음 → GPU 비교 대상에서 제외
