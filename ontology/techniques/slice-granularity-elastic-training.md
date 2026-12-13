# When a slice dies, continue on remaining slices without job restart (tens of seconds to reconfigure), ~97% throughput during recovery (`slice-granularity-elastic-training`)

- Category: `multi-device`
- Bottleneck: `gpu-idle`, `straggler`
- Repositories: 1

Also known as: If one slice dies, continue with the remaining slices without restarting the job (reconfiguration takes tens of seconds), about 97% throughput during recovery

## Cases

### [ref/google](../../analyses/ref__google.md)

- Evidence: [https://arxiv.org/abs/2507.06261 · Training Infrastructure: slice-granularity elasticity](https://arxiv.org/abs/2507.06261)
- Effect: claim: tens of seconds lost per interruption; ~97% throughput while recovering; vs 10+ min without elasticity; source: https://arxiv.org/abs/2507.06261; conditions: TPUv5p 8960-chip pods, several failures per hour
- Use in training: Removes the reschedule wait (10+ minutes) on failure in large-scale training

