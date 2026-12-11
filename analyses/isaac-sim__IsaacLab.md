# isaac-sim/IsaacLab — GPU 병렬 로봇 학습 프레임워크

## 개요
DirectRLEnv/ManagerBasedRLEnv 위에서 env 스텝 = 행동 처리 → decimation 하위 스텝(물리) → 보상·종료·리셋 → 관측. 물리는 PhysX, Newton(MJWarp/Kamino), ovphysx 백엔드 교체형.

## 속도 주장 (environment-performance.csv, RTX PRO 6000 Blackwell, 4096 env)
| 작업 | 백엔드 | runtime FPS | training(rsl_rl) FPS |
|---|---|---|---|
| Isaac-Ant | newton_mjwarp | 843,441 | 548,561 |
| Isaac-Ant | ovphysx | 632,438 | 388,631 |
| Isaac-Ant | isaacsim_physx | 487,565 | 304,266 |
| Isaac-Ant | newton_kamino | 123,800 | 111,771 |

## 기법
1. **substeps-in-kernel** — 백엔드가 decimation을 처리하면 한 번에(`_physics_handles_decimation`) ([direct_rl_env.py](https://github.com/isaac-sim/IsaacLab/blob/fc1f5ea4b6066913c85529761e748186f255189b/source/isaaclab/isaaclab/envs/direct_rl_env.py)).
2. **no-host-sync** — `reset_buf.nonzero()`가 CUDA 동기화를 일으킨다고 docstring에 명시, 마스크 기반 리셋 오버라이드가 None을 반환해 우회.
3. **mask-instead-of-branch** — 원형 버퍼 첫 푸시 채움을 `torch.where(out=)`로([circular_buffer.py](https://github.com/isaac-sim/IsaacLab/blob/fc1f5ea4b6066913c85529761e748186f255189b/source/isaaclab/isaaclab/utils/buffers/circular_buffer.py)).
4. **size-adaptive-shift-strategy** — 작은 프레임은 cat 2커널(실행 지연 지배), 큰 프레임은 슬롯별 복사(대역폭 지배).
5. **preallocated-out-reductions** — 보상 항 out= 기록, `sum(out=)`, `add_(alpha=dt)`, 가중치 0 항 건너뜀([reward_manager.py](https://github.com/isaac-sim/IsaacLab/blob/fc1f5ea4b6066913c85529761e748186f255189b/source/isaaclab/isaaclab/managers/reward_manager.py)).
6. **bench-record-provenance** — FPS 평균·표준편차·최대, VRAM, GPU 사용률, 드라이버, git 커밋을 CSV로.

## 학습에 쓰는 법
- 물리 백엔드 선택이 최대 레버(같은 작업 7배 차이).
- 스텝 경로에서 nonzero·boolean 인덱싱·any()·.item()을 찾아 마스크로 바꾼다.

## 반면교사
- render_interval < decimation이면 렌더 반복.

## 출처
- https://github.com/isaac-sim/IsaacLab/blob/fc1f5ea4b6066913c85529761e748186f255189b/source/isaaclab/isaaclab/envs/direct_rl_env.py
- https://github.com/isaac-sim/IsaacLab/blob/fc1f5ea4b6066913c85529761e748186f255189b/source/isaaclab/isaaclab/utils/buffers/circular_buffer.py
- https://github.com/isaac-sim/IsaacLab/blob/fc1f5ea4b6066913c85529761e748186f255189b/source/isaaclab/isaaclab/managers/reward_manager.py
- https://github.com/isaac-sim/IsaacLab/blob/fc1f5ea4b6066913c85529761e748186f255189b/docs/source/_static/benchmarks/environment-performance.csv
