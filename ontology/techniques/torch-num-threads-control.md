# --num-threads 로 PyTorch CPU 스레드 수 지정 (`torch-num-threads-control`)

- 분류: `thread-sync-reduction`
- 병목: `load-imbalance`, `thread-oversubscription`
- 사용 저장소: 1개

## 사례

### [DLR-RM/rl-baselines3-zoo](../../analyses/DLR-RM__rl-baselines3-zoo.md)

- 근거: [rl_zoo3/train.py · th.set_num_threads(args.num_threads)](https://github.com/DLR-RM/rl-baselines3-zoo/blob/d802099afb5ad62f75a0336e922416316162c07c/rl_zoo3/train.py)
- 학습에 쓰는 법: 작은 MLP 정책을 CPU 로 여러 개 병렬 학습할 때 프로세스당 스레드를 1~2 로 제한.
- 함정: 여러 실험을 동시에 돌릴 때 기본 스레드 수로 두면 코어 과다 구독

