# 몬테카를로 샘플을 std::async future 목록으로 num_threads 개까지만 띄우고 완료된 것만 회수 (`future-pool-throttled-montecarlo`)

- 분류: `cpu-parallel`
- 병목: `load-imbalance`, `thread-oversubscription`
- 사용 저장소: 1개

## 사례

### [RobotLocomotion/drake](../../analyses/RobotLocomotion__drake.md)

- 근거: [systems/analysis/monte_carlo.cc · MonteCarloSimulationParallel (std::list<std::future<int>> active_operations, IsFutureReady wait_for(1ms), while size < num_threads)](https://github.com/RobotLocomotion/drake/blob/b7e435642eec13fdfa17b15b1c892ede74df4c6b/systems/analysis/monte_carlo.cc)
- 학습에 쓰는 법: 길이가 제각각인 에피소드 평가를 동시 실행 수 상한으로 굴리면 과다 구독 없이 부하 균형.
- 함정: wait_for(1ms) 폴링 — 샘플이 아주 짧으면 폴링 지연이 지배
- 함정: 생성기 시드는 메인 스레드에서 순서대로 뽑아 재현성 유지(직렬판과 같은 결과)

