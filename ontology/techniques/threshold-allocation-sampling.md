# Low-cost memory profiling that records samples only when net alloc-free change exceeds a threshold (1MB) (`threshold-allocation-sampling`)

- Category: `diagnose`
- Bottleneck: `measurement-error`, `memory-capacity`
- Repositories: 1

Also known as: A low-overhead memory profile that records a sample only when the net allocation-minus-free change exceeds a threshold (1MB)

## Cases

### [plasma-umass/scalene](../../analyses/plasma-umass__scalene.md)

- Evidence: [src/include/thresholdsampler.hpp · ThresholdSampler::increment, decrement](https://github.com/plasma-umass/scalene/blob/df36d924c9284b9589cc21dd2bb0134d9d110f9d/src/include/thresholdsampler.hpp), [src/source/libscalene.cpp · DefaultAllocationSamplingRate](https://github.com/plasma-umass/scalene/blob/df36d924c9284b9589cc21dd2bb0134d9d110f9d/src/source/libscalene.cpp), [src/include/sampleheap.hpp · SampleHeap::samplingWindow](https://github.com/plasma-umass/scalene/blob/df36d924c9284b9589cc21dd2bb0134d9d110f9d/src/include/sampleheap.hpp)
- Use in training: Track at low cost on which lines the replay buffer and rollout storage grow memory
- Pitfalls: If the window is 0, every allocation is sampled -> performance collapse, so 0 or below is clamped to the default (the formal model assumes interval>0)
- Pitfalls: If allocation and free churn briefly, the net change is small and no sample is taken - an intended property

```
inline bool increment(uint64_t sample, void*, size_t& ret) {
  _increments += sample;
  if (unlikely(_increments >= _decrements + _sampleInterval)) {
    ret = _increments - _decrements; reset(); return true; }
  return false; }
constexpr uint64_t DefaultAllocationSamplingRate = 1 * 1048576ULL;  // 1 MB
```

