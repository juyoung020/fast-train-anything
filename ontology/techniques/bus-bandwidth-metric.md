# 집합 통신 시간을 연산별 계수 2(n-1)/n 등으로 보정한 버스 대역폭으로 보고해 하드웨어 상한과 직접 비교 (`bus-bandwidth-metric`)

- 분류: `measurement`
- 병목: `communication`, `measurement-error`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [NVIDIA/nccl-tests](../../analyses/NVIDIA__nccl-tests.md)

- 근거: [doc/PERFORMANCE.md · Bus bandwidth](https://github.com/NVIDIA/nccl-tests/blob/826b3e67e00e479cba37196806a5e310bf1adb20/doc/PERFORMANCE.md), [src/all_reduce.cu · AllReduceGetBw](https://github.com/NVIDIA/nccl-tests/blob/826b3e67e00e479cba37196806a5e310bf1adb20/src/all_reduce.cu)
- 학습에 쓰는 법: 학습 루프의 그래디언트 동기화 시간을 busbw 로 바꿔 PCIe/NVLink 상한 대비 몇 % 인지 본다
- 함정: reduce-scatter·all-gather 는 계수 (n-1)/n, broadcast·reduce 는 1, S 정의(총 배열 크기)가 연산마다 다름
- 함정: 작은 크기는 시간(지연), 큰 크기는 busbw 를 봐야 함 — 크기 구간을 섞어 평균 내면 안 됨

```
double baseBw = (double)(count * typesize) / 1.0E9 / sec;
*algBw = baseBw;
double factor = ((double)(2*(nranks - 1)))/((double)nranks);
*busBw = baseBw * factor;
```

