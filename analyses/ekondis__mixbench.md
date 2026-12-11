# ekondis/mixbench

## 개요
실측 루프라인 벤치. 하나의 템플릿 커널을 연산 반복 수 0…N으로 인스턴스화해 강도 스윕.

## 기법
- `roofline-analysis`: 강도별 GFLOP/s·GB/s → 꺾임점.
- `compile-time-intensity-sweep`:
```cuda
T tmps[granularity];  // 8 독립 레지스터 사슬(ILP)
tmps[j] = g_data[idx+j*stride+k*big_stride];   // stride=blockDim → coalesced
#pragma unroll TemperateUnroll ? 4 : 128
for(int i=0;i<compute_iterations;i++) tmps[j] = mad(tmps[j], tmps[j], seed);
if( equal(sum, conv_int<T>(-1)) ) g_data[...] = sum;  // DCE 방지
```
half2 `__hfma2`, fp64, int.

## 학습에 쓰는 법
GPU별 실측 꺾임점을 한 번 재 두고, 커널의 FLOP/B로 바운드 판정.

## 출처
- https://github.com/ekondis/mixbench/blob/e08a88bd367a1309f0c052dbfa40f02e659f49d2/mixbench-cuda/mix_kernels_cuda.cu
- https://github.com/ekondis/mixbench/blob/e08a88bd367a1309f0c052dbfa40f02e659f49d2/README.md
