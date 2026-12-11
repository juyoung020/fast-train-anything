# 참고 문서: Podracer(Anakin/Sebulba) · SEED RL
출처: https://arxiv.org/abs/2104.06272 , https://arxiv.org/abs/1910.06591
- Anakin: 환경을 JAX 로, `vmap(step_and_update)` → `fori_loop` → `pmap`. 호스트 CPU 는 스케줄만. Colab 8코어 TPU 에서 작은 망+그리드월드 "5 million steps per second", 메타학습 사례 16코어 "over 3 million steps per second", 24시간 약 100달러.
- Sebulba: 호스트당 8코어를 액터/학습자 코어로 분할, 액터 코어당 파이썬 스레드 1개가 환경 배치 스텝, 궤적은 장치 간 직접 전송. Atari 2억 프레임 8코어 약 1시간(약 2.88달러), 2048코어에서 "43 million frames per second"(Pong 1분 미만). 액터 배치 32→128 로 처리량 상승(본문 수치 "200 frames per second" 는 PDF 표기 그대로, 단위 의심).
- 데이터 효율 위해선 배치 대신 망 크기를 키워 TPU 이용률↑.
- SEED: 추론을 학습자로 중앙화 + 최적화된 통신, "millions of frames per second", "40% to 80% cost reduction".
연결 기법: actor-learner-device-split, central-batched-inference, gpu-resident-rollout
