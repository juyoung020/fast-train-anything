# Lane 0 runs the sim; 8 lanes per env split the observation write for coalesced stores (`coop-lanes-obs-write`)

- Category: `memory-layout`
- Bottleneck: `memory-bandwidth`, `uncoalesced-access`
- Repositories: 1

Also known as: Lane 0 runs the sim while 8 lanes per env share the observation write for coalesced stores

## Cases

### [PufferAI/PufferLib](../../analyses/PufferAI__PufferLib.md)

- Evidence: [ocean/breakout/breakout.cu · gpu_breakout_step_kernel (BREAKOUT_THREADS_PER_ENV 8, __syncwarp)](https://github.com/PufferAI/PufferLib/blob/64e45702080a4fd60873ba0fbd0de6f08a16520b/ocean/breakout/breakout.cu)
- Use in training: In thread-per-entity sims with long observation vectors, spread only the write stage across lanes to merge memory transactions
- Pitfalls: No early return before __syncwarp (partial-warp deadlock) - handle with an active flag

```
if (active && lane == 0) { ... gpu_breakout_step_frame(env, action, &reward, &terminal); }
// Reconv + visibility: other lanes must see lane-0's stores before reading state.
__syncwarp();
if (active) gpu_breakout_compute_observations_coop(&envs[idx], observations + idx*OBS_SIZE, lane, 8);
```

