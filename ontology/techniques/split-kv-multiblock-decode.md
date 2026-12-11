# 긴 KV 를 여러 CTA 가 나눠 부분 softmax(max, sum)를 만들고 마지막에 병합(멀티블록·flash-decoding) (`split-kv-multiblock-decode`)

- 분류: `attention-kernels`
- 병목: `latency-bound`, `low-occupancy`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [NVIDIA/TensorRT-LLM](../../analyses/NVIDIA__TensorRT-LLM.md)

- 근거: [cpp/kernels/xqa/mha_sm90.cu · kernel_mha (isMultiBlockMode, nbSubSeq)](https://github.com/NVIDIA/TensorRT-LLM/blob/3429d018f7e6bd4f2c0935984b2e85dc238a7133/cpp/kernels/xqa/mha_sm90.cu)
- 학습에 쓰는 법: 배치가 작고 문맥이 긴 평가·롤아웃에서 SM 을 채우려면 시퀀스 축을 쪼갠다
- 함정: 짧은 시퀀스에서는 병합 비용이 이득보다 커서 최소 타일 수 문턱을 둔다(multiBlockMinNbTiles, 코드에 튜닝 필요 표시)

```
bool const isMultiBlockMode = (maxNbSubSeq > 1 && nbTilesInUse >= multiBlockMinNbTiles);
uint32_t const nbSubSeq = isMultiBlockMode ? mha::min(nbTilesInUse / multiBlockMinNbTilesPerCta, maxNbSubSeq) : 1;
```

