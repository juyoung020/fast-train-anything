# K 캐시를 [B,H,Dh/x,L,x](x=16바이트 원소 수)로 두어 스레드마다 16B 벡터 적재 (`kv-cache-16b-interleaved-layout`)

- 분류: `memory-layout`
- 병목: `memory-bandwidth`, `uncoalesced-access`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [NVIDIA/TensorRT-LLM](../../analyses/NVIDIA__TensorRT-LLM.md)

- 근거: [cpp/tensorrt_llm/kernels/decoderMaskedMultiheadAttention/mmha_notes.md · k_cache layout](https://github.com/NVIDIA/TensorRT-LLM/blob/3429d018f7e6bd4f2c0935984b2e85dc238a7133/cpp/tensorrt_llm/kernels/decoderMaskedMultiheadAttention/mmha_notes.md)
- 학습에 쓰는 법: 개체별 상태를 읽는 커널은 한 스레드가 16B 단위로 연속 읽게 축을 재배치한다
- 함정: THREADS_PER_KEY 를 256/THREADS_PER_BLOCK 로 정하는 단순 휴리스틱(문서가 인정)

```
Layout: `[B, H, Dh/x, L, x]` where `x == QK_ELTS_IN_16B`, i.e., `x == 16` (FP8), `x == 8` (FP16), `x == 4` (FP32)
```

