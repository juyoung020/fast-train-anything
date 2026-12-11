# NVIDIA/nvbench

## 개요
CUB·Thrust 팀이 쓰는 CUDA 커널 마이크로벤치 프레임워크. 축(값·2의 거듭제곱·타입) 조합을 자동 스윕하고, 콜드/핫 측정·잡음 기준 종료·스로틀 폐기로 "믿을 수 있는 커널 시간"을 낸다.

## 기법
### 콜드 측정: L2 비우기 (`l2-flush-before-timing`)
`detail/l2flush.cuh` — `cudaDevAttrL2CacheSize`만큼 버퍼를 잡아 매 샘플 전 `cudaMemsetAsync`. L2보다 작은 입력이 HBM 피크를 넘는 것처럼 보이는 착시 제거.
### 블로킹 커널로 런치 미리 쌓기 (`blocking-kernel-launch-queue`)
```cpp
while (!(*flag) && (!use_timeout || now < timeout_point)) { now = device_clock::now(); }
```
매핑된 호스트 메모리 플래그를 1스레드 커널이 돌며 스트림을 막음 → 측정 대상 런치를 큐에 쌓고 → 타이머 시작 후 플래그 해제. CPU 런치 지연이 측정에 섞이지 않는다. 대상이 장치 동기화를 하면 교착 → 타임아웃·경고, `exec_tag::sync`.
### 잡음 수렴 종료 (`noise-convergence-stopping`)
stdrel: 상대 표준편차 < 0.5% 이고 총 측정 ≥ 0.5 s. 못 가면 마지막 64개 잡음값이 안정됐는지 16샘플마다 검사. entropy: 측정값 빈도표 엔트로피의 기울기 각도 < 0.048, R² ≥ 0.36(정렬 벡터 lower_bound — unordered_map보다 약 3배 빠름).
### 스로틀 폐기 (`throttle-aware-sample-discard`)
SM 클록 < 기본 클록×임계면 샘플 버리고 대기, 3회 넘게 연속이면 대기 시간 1.5배씩 증가.
### 핫 배치 (`hot-batch-size-prediction`)
목표 시간에 맞춰 반복 수 예측·2배 증가.
### 축 스윕·처리량 (`parameter-axis-sweep`, `effective-bandwidth-metric`)
`add_global_memory_reads/writes`, `add_element_count`로 GB/s·피크 %.

## 반면교사
측정 대상 내 `cudaDeviceSynchronize` → 블로킹 커널 교착.

## 출처
- https://github.com/NVIDIA/nvbench/blob/7ec2272b9199647f82f5021d74d545b2244678b9/nvbench/detail/l2flush.cuh
- https://github.com/NVIDIA/nvbench/blob/7ec2272b9199647f82f5021d74d545b2244678b9/nvbench/blocking_kernel.cu
- https://github.com/NVIDIA/nvbench/blob/7ec2272b9199647f82f5021d74d545b2244678b9/nvbench/detail/stdrel_criterion.cxx
- https://github.com/NVIDIA/nvbench/blob/7ec2272b9199647f82f5021d74d545b2244678b9/nvbench/detail/entropy_criterion.cxx
- https://github.com/NVIDIA/nvbench/blob/7ec2272b9199647f82f5021d74d545b2244678b9/nvbench/detail/measure_cold.cu
- https://github.com/NVIDIA/nvbench/blob/7ec2272b9199647f82f5021d74d545b2244678b9/nvbench/detail/measure_hot.cu
