# KV 캐시를 int8/저비트(TQ3/TQ4)로 저장해 메모리·대역폭 절감, 모드 비트필드로 선택 (`kv-cache-int8-quant`)

- 분류: `kv-cache`
- 병목: `kv-cache-memory`, `memory-bandwidth`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [alibaba/MNN](../../analyses/alibaba__MNN.md)

- 근거: [docs/transformers/llm.md · attention_mode](https://github.com/alibaba/MNN/blob/052fca7c26dc63138d83aabf77a94a99e4f4f4ae/docs/transformers/llm.md)
- 효과: claim: KV-INT8 은 짧은 문맥 prefill 이 5–14% 느려질 수 있음(Metal); source: docs/transformers/llm.md; conditions: Metal 백엔드, 양자화 KV는 융합 prefill에서 빠짐
- 학습에 쓰는 법: 긴 롤아웃의 트랜스포머 정책 추론에서 KV를 int8로 저장
- 함정: 양자화 KV를 켜면 Metal 융합 flash-attention 경로를 못 씀

```
attention_mode = flash_attention * 8 + kv_quant_mode   // 기본 8
0=不量化 1=Key int8 2=KV int8 3=Key TQ3 4=KV TQ3 5=Key TQ4 6=KV TQ4
```

