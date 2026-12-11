# NVIDIA/nccl-tests 분석

커밋 826b3e67e00e479cba37196806a5e310bf1adb20

## 개요
NCCL 성능·정확성 벤치. 핵심 가치는 **버스 대역폭(busbw)** 정의: 알고리즘 대역폭 `algbw = S/t` 에 연산별 계수를 곱해 랭크 수와 무관하게 링크 대역폭 B 와 직접 비교한다.

## 속도 주장
없음(측정 도구).

## 기법
### busbw 지표 (bus-bandwidth-metric)
all-reduce 의 최적 시간은 `t = (S/B)·2(n-1)/n` 이므로 `busbw = algbw·2(n-1)/n`. reduce-scatter·all-gather 는 `(n-1)/n`. `src/all_reduce.cu::AllReduceGetBw`:
```c
double factor = ((double)(2*(nranks - 1)))/((double)nranks);
*busBw = baseBw * factor;
```
- 학습에 쓰는 법: 그래디언트 동기화가 링크 상한의 몇 % 인지 계산해 통신이 병목인지 판단.

### 측정 루프 (measure-warmup-batch-sync, group-aggregated-collectives, cuda-graph-capture)
`src/common.cu`: warm-up(기본 1) 후 iters(기본 20) x agg_iters 를 그룹으로 묶어 한 번에 재고 `Allreduce(&deltaSec, average)` 로 랭크 평균. 옵션으로 CUDA Graph 재생 시간, blocking 모드.

## 검증
`CheckData` 가 원소 단위로 기대값 대조, 틀린 원소 수 출력.

## 반면교사
랭크 수가 다른 실험의 algbw 비교(상한이 다름).

## 출처
- https://github.com/NVIDIA/nccl-tests/blob/826b3e67e00e479cba37196806a5e310bf1adb20/doc/PERFORMANCE.md
- https://github.com/NVIDIA/nccl-tests/blob/826b3e67e00e479cba37196806a5e310bf1adb20/src/all_reduce.cu
- https://github.com/NVIDIA/nccl-tests/blob/826b3e67e00e479cba37196806a5e310bf1adb20/src/common.cu
