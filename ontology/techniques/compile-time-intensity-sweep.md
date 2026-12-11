# 연산 반복 수·원소/스레드·융합 정도를 템플릿 상수로 박아 강도별 커널을 각각 인스턴스화(완전 언롤, 독립 레지스터 사슬) (`compile-time-intensity-sweep`)

- 분류: `registers-occupancy`
- 병목: `instruction-throughput`, `latency-bound`
- 사용 저장소: 1개

## 사례

### [ekondis/mixbench](../../analyses/ekondis__mixbench.md)

- 근거: [mixbench-cuda/mix_kernels_cuda.cu · benchmark_func<T, blockdim, granularity, fusion_degree, compute_iterations, TemperateUnroll>](https://github.com/ekondis/mixbench/blob/e08a88bd367a1309f0c052dbfa40f02e659f49d2/mixbench-cuda/mix_kernels_cuda.cu)
- 학습에 쓰는 법: 커널 마이크로벤치에서 독립 누산기 여러 개+완전 언롤로 피크 근처 FLOP/s 확인, 실제 커널과 비교
- 함정: 결과를 안 쓰면 컴파일러가 계산을 지움 → 실행되지 않는 조건부 저장으로 살림
- 함정: half2는 __hfma2로 2배 처리량, sm_53 이상만

```
#define ELEMENTS_PER_THREAD (8)
#define FUSION_DEGREE (4)
T tmps[granularity];                       // 8개 독립 누산 레지스터 → ILP
tmps[j] = g_data[idx+j*stride+k*big_stride];   // stride=blockSize 로 병합 접근
#pragma unroll TemperateUnroll ? 4 : 128
for(int i=0; i<compute_iterations; i++) tmps[j] = mad(tmps[j], tmps[j], seed);
if( equal(sum, conv_int<T>(-1)) ) g_data[idx+k*big_stride] = sum;   // 절대 실행 안 되는 저장으로 DCE 방지
```

