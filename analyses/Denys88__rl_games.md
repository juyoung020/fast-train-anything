# Denys88/rl_games — GPU 시뮬레이터용 PPO/SAC

## 개요
IsaacGym/IsaacLab/MJLab에서 표준으로 쓰는 트레이너. 한 프로세스가 수천 env 텐서를 받아 GPU에서 롤아웃·GAE·업데이트를 한다.

## 속도 주장
| 출처 | 내용 |
|---|---|
| README | torch.compile 10-40% (이후 기본 off) |
| README | MicroDuck: rsl-rl 최종 수준을 16분 → 3분 |
| README | envpool 지원으로 ray 대비 3-4배 |

## 기법
1. **triton-gae-kernel** — [gae_kernel.py](https://github.com/Denys88/rl_games/blob/06188df27f4f292cff168f5d863a2f8283c95360/rl_games/triton_kernels/gae_kernel.py): (env,value)당 프로그램 1개가 지평선 역방향 스캔. 시간당 커널 H회 → 1회. 추정: 프로그램당 스칼라 처리라 lane 활용률은 낮다(PufferLib의 행당 스레드 + 16B 로드가 더 촘촘).
2. **same-autocast-rollout-update** — bf16이 정책 평균을 최대 0.4% 반올림 → 작은 σ에서 업데이트당 KL 0.01-0.03 잡음. 롤아웃·업데이트 같은 autocast, 기본 TF32([a2c_common.py](https://github.com/Denys88/rl_games/blob/06188df27f4f292cff168f5d863a2f8283c95360/rl_games/common/a2c_common.py)).
3. **grad-scaler-skip-detect-no-sync** — 스케일 감소로 건너뛴 스텝 감지.
4. **flat-grad-single-allreduce / DDP** 선택.
5. **running-stats-delta-merge** — 정규화 통계를 델타만 합산, FP64 버퍼. 전체 누계 재합산은 count 폭주 버그를 만든다(주석).
6. **gpu-resident-rollout** — 텐서 관측이면 numpy 왕복 없음.
7. **unit-norm-weight-projection** — FlashSAC 가중치 재투영([flash_sac_network.py](https://github.com/Denys88/rl_games/blob/06188df27f4f292cff168f5d863a2f8283c95360/rl_games/algos_torch/flash_sac_network.py)).

## 검증
tests/test_triton_gae.py(Triton vs 루프), benchmarks/bench_triton_gae.py.

## 반면교사
torch.compile 기본 on → off 회귀(README).

## 출처
- https://github.com/Denys88/rl_games/blob/06188df27f4f292cff168f5d863a2f8283c95360/rl_games/triton_kernels/gae_kernel.py
- https://github.com/Denys88/rl_games/blob/06188df27f4f292cff168f5d863a2f8283c95360/rl_games/common/a2c_common.py
- https://github.com/Denys88/rl_games/blob/06188df27f4f292cff168f5d863a2f8283c95360/rl_games/algos_torch/flash_sac_network.py
- https://github.com/Denys88/rl_games/blob/06188df27f4f292cff168f5d863a2f8283c95360/README.md
