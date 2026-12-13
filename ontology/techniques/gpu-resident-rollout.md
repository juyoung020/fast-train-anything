# Rollout, GAE, and update resident on GPU (`gpu-resident-rollout`)

- Category: `training-loop`
- Bottleneck: `dataloader-stall`, `gpu-idle`, `host-sync`, `pcie-transfer`, `python-overhead`
- Repositories: 6

Also known as: Keep replay and queue memory and sampling inside the graph as TF variables and ops / Keep the whole latent dataset as a device tensor and batch with torch.randint indexing (no DataLoader) / Preallocate the PPO rollout buffer on GPU, no copies between env and training / Take IsaacGym tensors as is and keep rollout buffers, episode statistics and minibatch indices on the GPU / Tensor observations go directly to ppo_device without numpy conversion; actions are passed to the env as tensors too / The whole of rollout, GAE and PPO update as one jax.jit(make_train)

## Cases

### [Denys88/rl_games](../../analyses/Denys88__rl_games.md)

- Evidence: [rl_games/common/a2c_common.py · A2CBase.env_step / preprocess_actions (is_tensor_obses)](https://github.com/Denys88/rl_games/blob/06188df27f4f292cff168f5d863a2f8283c95360/rl_games/common/a2c_common.py)
- Use in training: Keep the GPU sim and policy on the same device and exchange actions/observations only as tensors

```
if not self.is_tensor_obses:
    actions = actions.cpu().numpy()
```

### [gyuLee21/2026_AI_Pilot_Challenge-1st_Solution](../../analyses/gyuLee21__2026_AI_Pilot_Challenge-1st_Solution.md)

- Evidence: [cuda_fdm/ppo_gpu.py · _alloc_rollout_buffers](https://github.com/gyuLee21/2026_AI_Pilot_Challenge-1st_Solution/blob/6c315a2e54b51b20bebc4f6ef5f8dd2199d063ac/cuda_fdm/ppo_gpu.py)
- Use in training: 4096 envs x 64-step rollouts in a GPU-resident buffer.

### [kfxw/DiffGeo](../../analyses/kfxw__DiffGeo.md)

- Evidence: [src/diffgeo/train_diffusion.py · choice = torch.randint(..., device=device); batch = latent_tensor[choice]](https://github.com/kfxw/DiffGeo/blob/0da3def480a64ef67d1676fe04f19ab08f9b7153/src/diffgeo/train_diffusion.py)
- Use in training: Put replay buffers and small datasets entirely on GPU and sample via device indexing.

### [tensorforce/tensorforce](../../analyses/tensorforce__tensorforce.md)

- Evidence: [tensorforce/core/memories/replay.py · Replay.retrieve_timesteps (tf.random.uniform indices)](https://github.com/tensorforce/tensorforce/blob/b05defa283d8054d3165740c74c6604aa38c81d4/tensorforce/core/memories/replay.py)
- Use in training: Do replay-buffer sampling inside the device graph to remove host round trips.

### [vwxyzjn/cleanrl](../../analyses/vwxyzjn__cleanrl.md)

- Evidence: [cleanrl/ppo_continuous_action_isaacgym/ppo_continuous_action_isaacgym.py · RecordEpisodeStatisticsTorch, obs = torch.zeros(...).to(device), b_inds = torch.randperm(args.batch_size, device=device)](https://github.com/vwxyzjn/cleanrl/blob/fe8d8a03c41a7ef5b523e2e354bd01c363e786bb/cleanrl/ppo_continuous_action_isaacgym/ppo_continuous_action_isaacgym.py)
- Use in training: With a GPU sim, keep even statistics wrappers and shuffle indices on the device for zero CPU round trips
- Pitfalls: A numpy-based episode-statistics wrapper causes synchronization every step - a separate torch version of the wrapper is provided

```
self.episode_returns = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
b_inds = torch.randperm(args.batch_size, device=device)
```

### [xuecy22/AeroPlanax](../../analyses/xuecy22__AeroPlanax.md)

- Evidence: [train_heading.py · make_train / train_jit = jax.jit(make_train(config)) / jax.lax.scan(_env_step)](https://github.com/xuecy22/AeroPlanax/blob/40fe2dd8768a133e5adec9648f91b79617950970/train_heading.py)
- Use in training: Tie environment and training into the same XLA program to remove spans where the GPU waits for the host.
- Pitfalls: The whole training is one jit - compile time is long and intermediate checkpoints are saved only at the end

