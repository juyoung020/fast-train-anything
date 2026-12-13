# benfred/py-spy

## Overview
A Rust sampling profiler that reads CPython memory from outside the process. It copies thread state and frames using per-version bindgen structs (`src/python_bindings/`) for 2.3~3.15 (including free-threaded). record (flame graph/speedscope/chrome trace), top and dump modes.

## Techniques
### External sampling (`out-of-process-sampling`)
`python_spy.rs::_get_stack_traces`: query OS thread activity → (default) pause the process → list threads with `copy_struct(threads_head_address)` → copy frames. With `--nonblocking` it reads without stopping, so partial stacks are possible.
### Jittered sampling (`jittered-sampling-interval`)
```rust
let nanos = 1_000_000_000.0 * rand::rng().sample(self.exp);   // exponentially distributed interval
self.desired += Duration::from_nanos(nanos as u64);            // accumulate target time
```
The next sleep is shortened by the sample cost, and when it falls behind, delay is reported with Err. On Windows `timeBeginPeriod(1)`.
### GIL and idle discrimination (`gil-idle-aware-sampling`)
The GIL holder is the thread id that `_PyThreadState_Current` points to, and idle is decided from OS thread state. %GIL in the top view.

## Use in training
`py-spy record -o prof.svg --pid <training PID>` / use `--native` to get torch C++ frames too. If the GIL is at 100%, move to processes or the GPU instead of threads.

## Anti-patterns
Fixed-interval sampling aliasing (issue #94).

## Sources
- https://github.com/benfred/py-spy/blob/dd52a68d37ffc8eb7a2b6da02f3c9c21dec0a043/src/timer.rs
- https://github.com/benfred/py-spy/blob/dd52a68d37ffc8eb7a2b6da02f3c9c21dec0a043/src/python_spy.rs
- https://github.com/benfred/py-spy/blob/dd52a68d37ffc8eb7a2b6da02f3c9c21dec0a043/README.md
