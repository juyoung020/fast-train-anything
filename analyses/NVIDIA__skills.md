# NVIDIA/skills

## Overview
A collection of agent skills per NVIDIA product (724 SKILL.md files). No code, only procedures and checklists. It can be used directly as skill material for this project.

## Speed claims
None.

## Techniques
- **sim-step-graph-review-checklist** (`skills/newton-performance/SKILL.md` section 5). Six things to check when reviewing a simulation step loop.
  1. Whether the whole frame including collisions is captured as one graph, and whether warmup is done before capture
  2. Whether the number of substeps is odd while state is simply swapped within the captured frame
  3. Whether, after capture, arrays are replaced with new arrays instead of being written in place
  4. Whether there is any host read inside the frame (`.numpy()`, contact count, print)
  5. Whether capacities are set to defaults rather than measured maxima, and whether overflow is checked
  6. Whether rendering or logging happens inside the substep loop
- **scoped-timing-profile-first** (section 4 of the same file)
  - Measure time in separate ranges.
  - Exclude warmup, compilation and the first graph execution from the measurement.
  - Decide what to change only after confirming evidence with a profile.
  - Change only one thing at a time. Look at interlocked settings with a small bounded sweep.
  - Measure repeatedly before and after the change and rerun the accuracy check. Keep the change only if both pass.
- **frozen-reference-copy-port-loop** (`nsight-port-cpu-to-gpu`)
  - Freeze the original with `{fn}_reference`.
  - Keep accuracy scripts and performance scripts separate.
  - Stop after 3 failures per stage. A rollback procedure exists.
- **cuda-graph-scope-selection** (`nemo-mbridge-perf-cuda-graphs`)
  - The graph scope is chosen between the whole iteration and per TE layer.
  - Constraint: cannot be combined with NaN checks or CPU offloading. A static shape is required.

## Verification and measurement
Only documented procedures exist. Conclusion of the original text: CPU measurements do not prove GPU acceleration.

## Use in training
Use it as a review checklist when tying GPU simulation and training loops into graphs. In particular, item 4 (host reads) and item 6 (rendering and logging) are the main causes of GPU idle.

## Sources
- https://github.com/NVIDIA/skills/blob/77df7e6e2c3d0183984e589eec71739a415a0f66/skills/newton-performance/SKILL.md
- https://github.com/NVIDIA/skills/blob/77df7e6e2c3d0183984e589eec71739a415a0f66/skills/nsight-port-cpu-to-gpu/SKILL.md
- https://github.com/NVIDIA/skills/blob/77df7e6e2c3d0183984e589eec71739a415a0f66/skills/nemo-mbridge-perf-cuda-graphs/SKILL.md
