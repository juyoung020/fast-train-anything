# KV 캐시를 (아다마르 회전 후) 비대칭 INT4 로 양자화해 페이지 캐시에 저장, 디코드 커널 안에서 역양자화 (`kv-cache-lowbit-quant`)

- 분류: `kv-cache`
- 병목: `kv-cache-memory`, `memory-bandwidth`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [spcl/QuaRot](../../analyses/spcl__QuaRot.md)

- 근거: [quarot/transformers/kv_cache.py · MultiLayerPagedKVCache4Bit / asym_quantize_and_pack_i4](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/quarot/transformers/kv_cache.py), [quarot/kernels/flashinfer.cu · batch_decode_i4](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/quarot/kernels/flashinfer.cu)
- 학습에 쓰는 법: 긴 컨텍스트 정책(트랜스포머 정책)의 롤아웃 추론 메모리를 줄인다
- 함정: K 를 회전하면 q 에도 같은 회전을 적용해야 내적이 보존됨

```
head_dim if disable_quant else head_dim // 2,
dtype=torch.float16 if disable_quant else torch.uint8
q = matmul_had_cuda(q, dtype=self.hadamard_dtype)   # q 도 같은 회전으로 내적 불변
```

