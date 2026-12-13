# ARM-software/armnn analysis

## Overview
Arm inference engine (CpuAcc = Compute Library NEON, GpuAcc = Mali OpenCL, CpuRef). Commit `7f59c93`.

## Techniques
1. **Removing and hoisting inverse permutes** (`optimizations/OptimizeInversePermutes.hpp`, `MovePermuteUp.hpp`).
2. **BN folding** (`FuseBatchNorm.hpp`). The formula in the comment is wrong.
3. **Zero-copy input import** (`LoadedNetwork::EnqueueInput`): Import if the flags match, otherwise CopyMemGenericWorkload.

## Sources
- https://github.com/ARM-software/armnn/blob/7f59c936bb01b092b08837897e93149eeb7c75bf/src/armnn/optimizations/OptimizeInversePermutes.hpp
- https://github.com/ARM-software/armnn/blob/7f59c936bb01b092b08837897e93149eeb7c75bf/src/armnn/optimizations/MovePermuteUp.hpp
- https://github.com/ARM-software/armnn/blob/7f59c936bb01b092b08837897e93149eeb7c75bf/src/armnn/optimizations/FuseBatchNorm.hpp
- https://github.com/ARM-software/armnn/blob/7f59c936bb01b092b08837897e93149eeb7c75bf/src/armnn/LoadedNetwork.cpp
