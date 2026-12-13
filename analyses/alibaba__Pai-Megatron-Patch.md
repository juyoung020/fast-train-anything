# alibaba/Pai-Megatron-Patch — PAI's Megatron recipes

## Overview
Per-model Megatron-Core training scripts and checkpoint converters for Qwen, DeepSeek, Moonlight and others. There are almost no proprietary fast kernels; exposing configuration is the core (relevance partial).

## Techniques
- Optimizer offload ratio (0~1): Megatron-LM-250328 does not converge without the patch (README warning).
- Activation checkpointing sel/full/offload + number of layers.
- Theoretical memory estimator (`toolkits/auto_configurator/report_theoretical_memory.py`): based on the most heavily loaded shard.
- ETP (expert TP) separation: DeepSeek-V3 tp8-pp8-etp1-ep16.
- Distributed checkpoint converter (HF↔mcore torch_dist).

## Sources
- https://github.com/alibaba/Pai-Megatron-Patch/blob/a098ca5acbdeaf7172ce0393fa309b39a77506db/examples/deepseek_v3/README.md
- https://github.com/alibaba/Pai-Megatron-Patch/blob/a098ca5acbdeaf7172ce0393fa309b39a77506db/toolkits/auto_configurator/report_theoretical_memory.py
