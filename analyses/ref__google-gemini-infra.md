# Reference document: Gemini 1.0 / 2.5 / Gemma 3 training infrastructure
Source: https://arxiv.org/abs/2312.11805, https://arxiv.org/abs/2507.06261, https://arxiv.org/abs/2503.19786

## Cited numbers
- Gemini 1: "TPUv4 accelerators are deployed in "SuperPods" of 4096 chips"; optical switches reconfigure 4x4x4 cubes into "arbitrary 3D torus topologies in around 10 seconds". Model parallelism within a SuperPod, data parallelism across SuperPods.
- "redundant in-memory copies of the model state" → immediate recovery from a replica; "goodput ... increased from 85% to 97%".
- SDC: "SDC events to impact training every week or two"; isolated by deterministic replay. A single Python process (Pathways single controller).
- Gemini 2.5: TPUv5p "8960-chip pods", synchronous DP. Slice-level elasticity: "tens of seconds" per interruption, "around 97% throughput" during recovery, "10 or more minute" without elasticity. Failures "multiple times per hour".
- Split-phase SDC: immediate replay of a suspicious step + per-device intermediate checksum comparison, identified "within a few minutes", "around 0.25% of steps were replayed", of which "6%" were actual corruption.
- Gemma 3: TPUv5e 512 (1B) to TPUv5p 6144 (27B), ZeRO-3 optimizer sharding, multipod DCN data-replica reduction, distillation "256 logits per token", QAT about 5,000 steps, 14T tokens (27B).

## Connected techniques (ontology/repos/ref__google.yaml)
slice-granularity-elastic-training, sdc-deterministic-replay-checksum, in-memory-replica-recovery, single-controller-async-dataflow, sparse-teacher-logit-distillation, zero-redundancy-optimizer
