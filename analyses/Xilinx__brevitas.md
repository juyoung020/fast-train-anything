# Xilinx/brevitas

## Overview
A composable quantization research library. Scale, zero point, rounding and clamp are swapped in as TorchScript modules to experiment with arbitrary bit widths and minifloats. Supports QAT and PTQ (GPTQ/GPFQ, AdaRound, equalization, rotation), FINN/ONNX export. No speed kernels.

## Speed claims
None (for accuracy research).

## Techniques
### 1. Learned rounding (AdaRound)
floor(x)+p, where p is a stretched sigmoid clamped to 0~1. Hardened with p>0.5 at evaluation.

### 2. Learned scale initialized from statistics
For the first N steps of QAT, activation statistics are collected into a buffer by momentum average and then copied in place into the learned parameter.

### 3. Delayed quantization
During quant_delay_steps the original passes through, and afterwards the quantized value is used.

## Use in training
- Policy-network QAT schedule: converge first in floating point → initialize scales from statistics → learned scales.
- Before deployment, train only rounding briefly to recover low-bit accuracy.

## Anti-patterns
- A Python integer-counter branch is a cause of recompilation in a compiled graph (estimated).

## Sources
- https://github.com/Xilinx/brevitas/blob/47d3b31ccdc23d6e0af8c6ddb31efd3abb5b9344/src/brevitas/core/function_wrapper/learned_round.py
- https://github.com/Xilinx/brevitas/blob/47d3b31ccdc23d6e0af8c6ddb31efd3abb5b9344/src/brevitas/core/scaling/standalone.py
- https://github.com/Xilinx/brevitas/blob/47d3b31ccdc23d6e0af8c6ddb31efd3abb5b9344/src/brevitas/core/quant/delay.py
