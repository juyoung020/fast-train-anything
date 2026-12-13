# ref/huggingface

- URL: https://huggingface.co/spaces/nanotron/ultrascale-playbook
- commit: `0`
- relevance: core

## Overview

The Ultra-Scale Playbook: memory formulas and parallelism selection rules distilled from more than 4,100 experiments up to 512 GPUs.

## Techniques

### preflight-memory-budget — compute first at 16 bytes per parameter (bf16 2 + gradient 2 + fp32 master 4 + Adam 8, 20 with fp32 accumulation) and activations = L·s·b·h·(34+5·a·s/h), then decide the parallelism

- Category `diagnose`, Bottleneck memory-capacity, activation-memory
- Evidence: [https://nanotron-ultrascale-playbook.static.hf.space/index.html · Memory usage in Transformers](https://nanotron-ultrascale-playbook.static.hf.space/index.html)
- Effect: selective recomputation cuts GPT-3 175B activations by 70% for 2.7% more compute; full recomputation adds 30-40% ()
- Pitfalls: taking TP outside the node (8→16) costs ~43%, and PP ~14%
- Pitfalls: beyond DP 512, communication cannot be fully hidden
- Use in training: set the global batch in the order max mbs → DP → gradient accumulation.

## Notes

- ZeRO-3 communication 3Ψ vs ZeRO-2 2Ψ; 1F1B reduces only activation memory, not the bubble (p-1)/m.
