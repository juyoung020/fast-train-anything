# tonegas/nnodely analysis

- Commit 9237c71efdb09b38e86632056ea9438960437519 / 72 stars / MIT / relevance: partial

## Overview
Assemble FIR, fuzzy, local-model, ODE (Euler/midpoint/Heun/RK4) and derivative/integral layers into structured dynamics models and train with Keras. Closed-loop generation (`model.loop()`, `Loop`) and system-identification metric validation.

## Techniques
1. **scan rollout** (`layers/loop.py`): while_loop for TF, keras.ops.scan for the rest. State feedback with window shifting (`_shift_window`).
2. **CPU by default**: README "small models run fastest" on CPU, with the GPU via an environment variable.
3. **Window-unrolled data loader** (`core/dataloader.py`): windows that do not cross recording boundaries, sequence-wise.

## Use in training
When doing multistep prediction or model-based RL rollouts with a learned dynamics model, compile with scan, and for small networks compare CPU and GPU by measurement.

## Sources
- https://github.com/tonegas/nnodely/blob/9237c71efdb09b38e86632056ea9438960437519/src/nnodely/layers/loop.py
- https://github.com/tonegas/nnodely/blob/9237c71efdb09b38e86632056ea9438960437519/src/nnodely/core/dataloader.py
- https://github.com/tonegas/nnodely/blob/9237c71efdb09b38e86632056ea9438960437519/README.md
