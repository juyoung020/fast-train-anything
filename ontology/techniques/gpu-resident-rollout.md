# 텐서 관측이면 numpy 변환 없이 ppo_device 로 바로, 행동도 텐서로 env 에 전달 (`gpu-resident-rollout`)

- 분류: `training-loop`
- 병목: `dataloader-stall`, `host-sync`, `pcie-transfer`, `python-overhead`
- 사용 저장소: 3개

다른 이름: IsaacGym 텐서를 그대로 받아 롤아웃 버퍼·에피소드 통계·미니배치 인덱스까지 GPU 에 / 잠재 데이터셋 전체를 장치 텐서로 두고 torch.randint 인덱싱으로 배치(DataLoader 없음) / 텐서 관측이면 numpy 변환 없이 ppo_device 로 바로, 행동도 텐서로 env 에 전달

## 사례

### [Denys88/rl_games](../../analyses/Denys88__rl_games.md)

- 근거: [rl_games/common/a2c_common.py · A2CBase.env_step / preprocess_actions (is_tensor_obses)](https://github.com/Denys88/rl_games/blob/06188df27f4f292cff168f5d863a2f8283c95360/rl_games/common/a2c_common.py)
- 학습에 쓰는 법: GPU 시뮬과 정책을 같은 장치에 두고 행동·관측을 텐서로만 교환

```
if not self.is_tensor_obses:
    actions = actions.cpu().numpy()
```

### [kfxw/DiffGeo](../../analyses/kfxw__DiffGeo.md)

- 근거: [src/diffgeo/train_diffusion.py · choice = torch.randint(..., device=device); batch = latent_tensor[choice]](https://github.com/kfxw/DiffGeo/blob/0da3def480a64ef67d1676fe04f19ab08f9b7153/src/diffgeo/train_diffusion.py)
- 학습에 쓰는 법: 리플레이 버퍼·작은 데이터셋은 GPU에 통째로 올리고 장치 인덱싱으로 샘플링.

### [vwxyzjn/cleanrl](../../analyses/vwxyzjn__cleanrl.md)

- 근거: [cleanrl/ppo_continuous_action_isaacgym/ppo_continuous_action_isaacgym.py · RecordEpisodeStatisticsTorch, obs = torch.zeros(...).to(device), b_inds = torch.randperm(args.batch_size, device=device)](https://github.com/vwxyzjn/cleanrl/blob/fe8d8a03c41a7ef5b523e2e354bd01c363e786bb/cleanrl/ppo_continuous_action_isaacgym/ppo_continuous_action_isaacgym.py)
- 학습에 쓰는 법: GPU 시뮬이면 통계 래퍼·셔플 인덱스까지 장치에 두어 CPU 왕복 0
- 함정: numpy 로 된 에피소드 통계 래퍼를 쓰면 매 스텝 동기화 발생 — torch 버전 래퍼를 따로 둠

```
self.episode_returns = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
b_inds = torch.randperm(args.batch_size, device=device)
```

