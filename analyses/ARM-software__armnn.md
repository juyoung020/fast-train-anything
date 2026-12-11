# ARM-software/armnn 분석

## 개요
Arm 추론 엔진(CpuAcc=Compute Library NEON, GpuAcc=Mali OpenCL, CpuRef). 커밋 `7f59c93`.

## 기법
1. **역 permute 제거·위로 이동** (`optimizations/OptimizeInversePermutes.hpp`, `MovePermuteUp.hpp`).
2. **BN 접기** (`FuseBatchNorm.hpp`). 주석 수식 오류 있음.
3. **입력 import 무복사** (`LoadedNetwork::EnqueueInput`) — 플래그 맞으면 Import, 아니면 CopyMemGenericWorkload.

## 출처
- https://github.com/ARM-software/armnn/blob/7f59c936bb01b092b08837897e93149eeb7c75bf/src/armnn/optimizations/OptimizeInversePermutes.hpp
- https://github.com/ARM-software/armnn/blob/7f59c936bb01b092b08837897e93149eeb7c75bf/src/armnn/optimizations/MovePermuteUp.hpp
- https://github.com/ARM-software/armnn/blob/7f59c936bb01b092b08837897e93149eeb7c75bf/src/armnn/optimizations/FuseBatchNorm.hpp
- https://github.com/ARM-software/armnn/blob/7f59c936bb01b092b08837897e93149eeb7c75bf/src/armnn/LoadedNetwork.cpp
