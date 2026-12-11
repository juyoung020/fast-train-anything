# 2비트 가중치 풀기 비용을 여러 활성 행에 나눠 쓰는 '활성 병렬' vs 여러 가중치 행을 한 호출에 처리하는 '가중치 병렬'을 배치 크기로 선택 (`weight-vs-activation-parallel-unpack`)

- 분류: `cache-blocking`
- 병목: `cache-miss`, `instruction-throughput`
- 사용 저장소: 1개

## 사례

### [microsoft/BitNet](../../analyses/microsoft__BitNet.md)

- 근거: [src/ggml-bitnet-mad.cpp · ACT_PARALLEL](https://github.com/microsoft/BitNet/blob/0b341e582afbf9e1011f24744b554c96a3477eb5/src/ggml-bitnet-mad.cpp), [src/README.md · Weight & Activation Parallelism](https://github.com/microsoft/BitNet/blob/0b341e582afbf9e1011f24744b554c96a3477eb5/src/README.md)
- 효과: claim: 2048³ GEMM 173.2ms → 93.3ms (활성 병렬); source: src/README.md; conditions: AMD EPYC 7V13 1스레드
- 학습에 쓰는 법: 풀기(디코드) 비용이 있는 압축 가중치는 배치 축으로 재사용해 상각
- 함정: 배치 1(GEMV)에서는 가중치 병렬이 더 빠름 — 기본값(활성 병렬)이 모든 경우 최선은 아님

```
#define ROW_BLOCK_SIZE 4
#define COL_BLOCK_SIZE 128
#define PARALLEL_SIZE 4
```

