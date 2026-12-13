# Initial-condition pool + masked reset (`ic-pool-masked-reset`)

- Category: `training-loop`
- Bottleneck: `host-sync`, `launch-overhead`, `python-overhead`, `wallclock-eval-cost`
- Repositories: 6

Also known as: Partial reset by index of only the done environments + resample the reference signal / Partial reset writes the mask into a fixed-address bool buffer (shared torch↔warp) and replays the captured reset graph / Prebuild an initial-condition pool and reset only finished envs via index gather / Put domain randomization in the reset pipeline under jit, NEXT_STEP auto-reset / Reset by restoring an initial qpos/qvel snapshot (no reload) / Reset from an initial ECM copy (ResetTo)

## Cases

### [Farama-Foundation/Gymnasium-Robotics](../../analyses/Farama-Foundation__Gymnasium-Robotics.md)

- Evidence: [gymnasium_robotics/envs/robot_env.py · _reset_sim (mj_resetData + copy initial_qpos + mj_forward)](https://github.com/Farama-Foundation/Gymnasium-Robotics/blob/600a0b425b5a8df64927c88feb9f8b36d9bfeeb6/gymnasium_robotics/envs/robot_env.py)
- Use in training: On reset copy saved state instead of rebuilding the model
- Pitfalls: a single snapshot — no batched/masked reset

### [TensorAeroSpace/TensorAeroSpace](../../analyses/TensorAeroSpace__TensorAeroSpace.md)

- Evidence: [tensoraerospace/envs/b747_vec_torch.py · ImprovedB747VecEnvTorch._reset_done](https://github.com/TensorAeroSpace/TensorAeroSpace/blob/c4def9bda8035ec6996ed1a92bf63e14f0f4954e/tensoraerospace/envs/b747_vec_torch.py)
- Use in training: In auto-reset batched environments, reset only finished entities, but if fully GPU-resident is wanted, switch to a where-mask reset to remove syncs.
- Pitfalls: torch.where(done) and the numel() check, plus mask.sum().item() per signal type, cause host sync (_sample_reference_for_indices)

```
idx = torch.where(done)[0]
if idx.numel() == 0:
    return
self.state[idx] = self._x0
self._sample_reference_for_indices(idx)
```

### [gazebosim/gz-sim](../../analyses/gazebosim__gz-sim.md)

- Evidence: [src/SimulationRunner.cc · entityCompMgr.ResetTo(this->initialEntityCompMgr)](https://github.com/gazebosim/gz-sim/blob/b24cfeade5084df4712d5e232678784c17a39706/src/SimulationRunner.cc)
- Use in training: Restore an initial-state snapshot instead of reloading the world

### [google-deepmind/mujoco_playground](../../analyses/google-deepmind__mujoco_playground.md)

- Evidence: [third_party/reaf_sim/reaf/simulation/torch/_src/core/simulator.py · Simulator.reset](https://github.com/google-deepmind/mujoco_playground/blob/6f0fd184bcc6e14d2cc30cb14a64b3fb0a16c918/third_party/reaf_sim/reaf/simulation/torch/_src/core/simulator.py)
- Use in training: Auto-reset writes to a mask buffer and replays a fixed graph; same launch regardless of reset env count.
- Pitfalls: if the buffer address changes the graph reads a stale address; prevented by data_ptr assertions

```
if env_mask is None: self._reset_bool[:] = True
else: self._reset_bool[:] = env_mask
assert self._reset_bool.data_ptr() == self._reset_wp_array.ptr
wp.capture_launch(self._graph_captures["reset_data"])
```

### [gyuLee21/2026_AI_Pilot_Challenge-1st_Solution](../../analyses/gyuLee21__2026_AI_Pilot_Challenge-1st_Solution.md)

- Evidence: [cuda_fdm/rl_env.py · _ensure_ic_pool](https://github.com/gyuLee21/2026_AI_Pilot_Challenge-1st_Solution/blob/6c315a2e54b51b20bebc4f6ef5f8dd2199d063ac/cuda_fdm/rl_env.py)
- Use in training: Handle resets via gather on GPU to remove host round trips during rollout.
- Pitfalls: first reset still has a nonzero().tolist() host sync

### [learnsyslab/crazyflow](../../analyses/learnsyslab__crazyflow.md)

- Evidence: [crazyflow/envs/drone_env.py · DroneEnv (append_fn(reset_pipeline, reset_randomization), _marked_for_reset, AutoresetMode.NEXT_STEP)](https://github.com/learnsyslab/crazyflow/blob/e9d5f32243830e0c4d779fca11ee0e3051765486/crazyflow/envs/drone_env.py)
- Use in training: Wrap reset and randomization in on-device jit functions to eliminate host involvement in vector env resets.

