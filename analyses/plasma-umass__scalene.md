# plasma-umass/scalene

## Overview
A line-level CPU (Python/native/system), GPU, memory and copy-volume profiler. The LD_PRELOAD `libscalene` wraps malloc/free/memcpy, and the Python side samples with timer signals.

## Speed claims
| Claim | Source |
|---|---|
| Overhead usually 10–20% or less | README.md |
| 35% slowdown on Pyperformance | README.md |

## Techniques
### Python/native separation (`signal-deferral-python-native-split`)
CPython handles signals only at bytecode boundaries → a signal during a C call is delayed. The delayed excess time = native time. `c_time = max(elapsed.virtual - python_time, 0)`, and in wall-clock mode, immediately after a CALL it counts as native.
### Threshold allocation sampling (`threshold-allocation-sampling`)
`ThresholdSampler`: records only when the difference between cumulative allocations and frees exceeds 1MB. The cost is one addition + a branch (unlikely). A 0 window is forbidden (premise of the formal model).
### Copy-volume sampling (`copy-volume-sampling`)
A memcpy wrapper, 7MB interval.
### Formal verification (`formally-verified-profiler-core`)
formal/lean: proofs of the sampler and attribution properties, extracted core.

## Use in training
`scalene run --cpu-only train.py` → vectorize lines with a high share of pure Python. Lines with memory growth = buffer-leak candidates. Lines with large copy volume = transfers between devices.

## Sources
- https://github.com/plasma-umass/scalene/blob/df36d924c9284b9589cc21dd2bb0134d9d110f9d/scalene/scalene_cpu_profiler.py
- https://github.com/plasma-umass/scalene/blob/df36d924c9284b9589cc21dd2bb0134d9d110f9d/src/include/thresholdsampler.hpp
- https://github.com/plasma-umass/scalene/blob/df36d924c9284b9589cc21dd2bb0134d9d110f9d/src/include/sampleheap.hpp
- https://github.com/plasma-umass/scalene/blob/df36d924c9284b9589cc21dd2bb0134d9d110f9d/README.md
