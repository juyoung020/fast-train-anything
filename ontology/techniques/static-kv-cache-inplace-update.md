# 최대 길이로 미리 잡은 KV 캐시를 dynamic_update_slice로 위치만 덮어써 형상 고정(재할당·concat 없음), K 시퀀스 축 위치 선택 (`static-kv-cache-inplace-update`)

- 분류: `kv-cache`
- 병목: `memory-roundtrip`, `recompilation`
- 사용 저장소: 1개

## 사례

### [google-ai-edge/litert-torch](../../analyses/google-ai-edge__litert-torch.md)

- 근거: [litert_torch/generative/export_hf/core/cache.py · _update_kv_impl / LiteRTLMCacheLayer (k_ts_idx)](https://github.com/google-ai-edge/litert-torch/blob/fa6b3d3f4f342a3fa0d1accf4f3ced47e47adbfe/litert_torch/generative/export_hf/core/cache.py)
- 학습에 쓰는 법: 롤아웃 중 트랜스포머 정책의 KV를 고정 크기 버퍼에 위치 기반 갱신해 형상 고정·재컴파일 없음
- 함정: 슬라이딩 윈도 어텐션은 별도 갱신(_update_kv_sliding_impl) — 링 버퍼 여부를 백엔드에 넘김

```
KeyCache = Shaped[Tensor, "1 BK S H"] | Shaped[Tensor, "1 BK H S"]   # 시퀀스 축 위치 둘 다 지원
k_slice_indices = _get_slice_indices(positions.clone(), cache_dim, k_ts_idx)
k = tfl_dus.dynamic_update_slice(key_state, k_slice, k_slice_indices)
# GPU 는 gpu_cache_update.cache_update composite 로 대체(apply_gpu_composites)
```

