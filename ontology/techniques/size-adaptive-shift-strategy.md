# Ring buffer shift branches on frame size: small uses 2-kernel cat (latency bound), large uses per-slot copy (bandwidth bound) (`size-adaptive-shift-strategy`)

- Category: `memory-layout`
- Bottleneck: `launch-overhead`, `memory-bandwidth`
- Repositories: 1

Also known as: Branch ring buffer shifts on frame size — small uses 2-kernel cat (latency-bound), large uses per-slot copy (bandwidth-bound)

## Cases

### [isaac-sim/IsaacLab](../../analyses/isaac-sim__IsaacLab.md)

- Evidence: [source/isaaclab/isaaclab/utils/buffers/circular_buffer.py · CircularBuffer.append (_STAGED_SHIFT_MAX_FRAME_BYTES)](https://github.com/isaac-sim/IsaacLab/blob/fc1f5ea4b6066913c85529761e748186f255189b/source/isaaclab/isaaclab/utils/buffers/circular_buffer.py)
- Use in training: For the same op, pick fewest launches or fewest bytes depending on which bottleneck dominates at that size
- Pitfalls: Read API is LIFO but internal storage has the oldest at index 0 — stacked view is zero-copy

```
if k > 2 and data.numel() * data.element_size() <= _STAGED_SHIFT_MAX_FRAME_BYTES:
    # small frames are launch bound: stage the overlapping shift in two kernels regardless of K
    self._buffer.copy_(torch.cat((self._buffer.narrow(k_pos, 1, k - 1), data.unsqueeze(k_pos)), dim=k_pos))
else:
    # large frames are bandwidth bound: front-to-back slot copies move the least data
```

