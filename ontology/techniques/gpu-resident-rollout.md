# 텐서 관측이면 numpy 변환 없이 ppo_device 로 바로, 행동도 텐서로 env 에 전달 (`gpu-resident-rollout`)

- 분류: `training-loop`
- 병목: `dataloader-stall`, `gpu-idle`, `host-sync`, `pcie-transfer`, `python-overhead`
- 사용 저장소: 6개

다른 이름: IsaacGym 텐서를 그대로 받아 롤아웃 버퍼·에피소드 통계·미니배치 인덱스까지 GPU 에 / PPO rollout 버퍼를 GPU 에 미리 할당해 env 와 학습 사이 복사 없음 / 롤아웃·GAE·PPO 업데이트 전체를 jax.jit(make_train) 하나로 / 리플레이·큐 메모리와 샘플링을 TF 변수·연산으로 그래프 안에 둠 / 잠재 데이터셋 전체를 장치 텐서로 두고 torch.randint 인덱싱으로 배치(DataLoader 없음) / 텐서 관측이면 numpy 변환 없이 ppo_device 로 바로, 행동도 텐서로 env 에 전달

## 사례

### [Denys88/rl_games](../../analyses/Denys88__rl_games.md)

- 근거: [rl_games/common/a2c_common.py · A2CBase.env_step / preprocess_actions (is_tensor_obses)](https://github.com/Denys88/rl_games/blob/06188df27f4f292cff168f5d863a2f8283c95360/rl_games/common/a2c_common.py)
- 학습에 쓰는 법: GPU 시뮬과 정책을 같은 장치에 두고 행동·관측을 텐서로만 교환

```
if not self.is_tensor_obses:
    actions = actions.cpu().numpy()
```

### [gyuLee21/2026_AI_Pilot_Challenge-1st_Solution](../../analyses/gyuLee21__2026_AI_Pilot_Challenge-1st_Solution.md)

- 근거: [cuda_fdm/ppo_gpu.py · _alloc_rollout_buffers](https://github.com/gyuLee21/2026_AI_Pilot_Challenge-1st_Solution/blob/6c315a2e54b51b20bebc4f6ef5f8dd2199d063ac/cuda_fdm/ppo_gpu.py)
- 학습에 쓰는 법: 4096 env × 64 스텝 rollout 을 GPU 상주 버퍼로.

### [kfxw/DiffGeo](../../analyses/kfxw__DiffGeo.md)

- 근거: [src/diffgeo/train_diffusion.py · choice = torch.randint(..., device=device); batch = latent_tensor[choice]](https://github.com/kfxw/DiffGeo/blob/0da3def480a64ef67d1676fe04f19ab08f9b7153/src/diffgeo/train_diffusion.py)
- 학습에 쓰는 법: 리플레이 버퍼·작은 데이터셋은 GPU에 통째로 올리고 장치 인덱싱으로 샘플링.

### [tensorforce/tensorforce](../../analyses/tensorforce__tensorforce.md)

- 근거: [tensorforce/core/memories/replay.py · Replay.retrieve_timesteps (tf.random.uniform 인덱스)](https://github.com/tensorforce/tensorforce/blob/b05defa283d8054d3165740c74c6604aa38c81d4/tensorforce/core/memories/replay.py)
- 학습에 쓰는 법: 리플레이 버퍼 샘플링을 장치 그래프 안에서 해 호스트 왕복을 없앤다.

### [vwxyzjn/cleanrl](../../analyses/vwxyzjn__cleanrl.md)

- 근거: [cleanrl/ppo_continuous_action_isaacgym/ppo_continuous_action_isaacgym.py · RecordEpisodeStatisticsTorch, obs = torch.zeros(...).to(device), b_inds = torch.randperm(args.batch_size, device=device)](https://github.com/vwxyzjn/cleanrl/blob/fe8d8a03c41a7ef5b523e2e354bd01c363e786bb/cleanrl/ppo_continuous_action_isaacgym/ppo_continuous_action_isaacgym.py)
- 학습에 쓰는 법: GPU 시뮬이면 통계 래퍼·셔플 인덱스까지 장치에 두어 CPU 왕복 0
- 함정: numpy 로 된 에피소드 통계 래퍼를 쓰면 매 스텝 동기화 발생 — torch 버전 래퍼를 따로 둠

```
self.episode_returns = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
b_inds = torch.randperm(args.batch_size, device=device)
```

### [xuecy22/AeroPlanax](../../analyses/xuecy22__AeroPlanax.md)

- 근거: [train_heading.py · make_train / train_jit = jax.jit(make_train(config)) / jax.lax.scan(_env_step)](https://github.com/xuecy22/AeroPlanax/blob/40fe2dd8768a133e5adec9648f91b79617950970/train_heading.py)
- 학습에 쓰는 법: 환경과 학습을 같은 XLA 프로그램으로 묶어 GPU 가 호스트를 기다리는 구간을 없앤다.
- 함정: 학습 전체가 한 번의 jit — 컴파일 시간이 길고 중간 체크포인트는 끝에서만 저장

