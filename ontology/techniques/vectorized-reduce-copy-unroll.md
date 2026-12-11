# 128비트 팩 단위 휘발성 적재 + 워프 "hunk" 언롤로 다중 소스 감산·다중 목적지 복사를 한 루프에 (`vectorized-reduce-copy-unroll`)

- 분류: `memory-layout`
- 병목: `instruction-throughput`, `memory-bandwidth`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [NVIDIA/nccl](../../analyses/NVIDIA__nccl.md)

- 근거: [src/device/common_kernel.h · reduceCopyPacks](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/device/common_kernel.h), [src/device/op128.h · load128 / store128](https://github.com/NVIDIA/nccl/blob/351f33fd087e0c4d0cfb99f1c61dc13da7996c28/src/device/op128.h)
- 학습에 쓰는 법: 여러 버퍼를 더하는 커스텀 감산(앙상블 평균·멀티 GPU 리플레이 병합)은 16B 팩·워프 연속 언롤로 짠다
- 함정: 16B 정렬이 아니면 공유메모리로 한 번 거쳐(LL128 loadRegsBegin) 정렬해 적재
- 함정: MinSrcs/MaxSrcs 를 템플릿 상수로 둬 소스 수 분기를 컴파일 시 제거

```
constexpr int BytePerHunk = Unroll * WARP_SIZE * BytePerPack;
for (int u = 0; u < Unroll; u++) {
  acc[u] = ld_volatile_global<BytePerPack>(minSrcs[0]);
  minSrcs[0] += WARP_SIZE * BytePerPack;
}
for (s = 1; s < MinSrcs; s++) ... acc[u] = applyReduce(redFn, acc[u], tmp[u]);
```

