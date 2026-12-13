# ref/anthropic

- URL: https://www.anthropic.com/engineering/a-postmortem-of-three-recent-issues
- commit: `0`
- relevance: partial

## Overview

An Anthropic postmortem: wrong tokens only at certain batch sizes because of XLA:TPU approximate top-k and mixed bf16/fp32 precision.

## Techniques

### exact-op-precision-consistency — unify operations that make the same decision to the same precision (fp32), and use exact top-k instead of approximate top-k, accepting a small efficiency loss

- Category `verification`, Bottleneck correctness-risk
- Evidence: [https://www.anthropic.com/engineering/a-postmortem-of-three-recent-issues · approximate top-k bug](https://www.anthropic.com/engineering/a-postmortem-of-three-recent-issues)
- Pitfalls: the xla_allow_excess_precision default of true promotes only some operations to fp32
- Pitfalls: approximate-operation errors appeared and disappeared depending on batch size, configuration and debugging tools: evaluation could not catch them
- Use in training: before using approximate operations in RL sampling and evaluation paths, run a per-batch-size comparison test.

