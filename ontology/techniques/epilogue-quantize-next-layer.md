# GEMM 에필로그에서 출력을 (스무딩 계수 곱 후) 워프 단위 최대값 축소·스케일 계산으로 바로 4비트 양자화해 다음 층 입력 형식으로 기록 (`epilogue-quantize-next-layer`)

- 분류: `kernel-fusion`
- 병목: `memory-roundtrip`, `postprocessing-cost`
- 사용 저장소: 1개

## 사례

### [nunchux-ai/nunchaku](../../analyses/nunchux-ai__nunchaku.md)

- 근거: [src/kernels/zgemm/gemm_w4a4.cuh · EpilogueQuantize / quantize_w4a4_fp4_from_fpsum_warp](https://github.com/nunchux-ai/nunchaku/blob/302e0e97024ebd68688fe890e5df83731edf7b54/src/kernels/zgemm/gemm_w4a4.cuh)
- 학습에 쓰는 법: 저정밀 연쇄 층에서 고정밀 출력을 메모리에 썼다 다시 읽어 양자화하는 왕복을 없앤다
- 함정: MMA 조각 배치에서 같은 그룹을 가진 레인끼리 셔플 축소해야 하므로 레인 매핑을 PTX 조각 규약에 맞춤

```
// lane 0,1,2,3 / 4,5,6,7 / ...  should have identical maxvalue now
qpacks[j][i] = quantize_float2_fp4(fval) << (laneId % 4 * 8);
half2_t ws1 = broadcast_wscale(smooth, (group * NUM_PACKS + j) * 4, laneId);
```

