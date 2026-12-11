# 가중치·KV 캐시를 mmap으로 두어 메모리 부족 시 디스크로 넘김 (`mmap-weights-low-memory`)

- 분류: `memory-saving`
- 병목: `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [alibaba/MNN](../../analyses/alibaba__MNN.md)

- 근거: [docs/transformers/llm.md · use_mmap / kvcache_mmap / chunk](https://github.com/alibaba/MNN/blob/052fca7c26dc63138d83aabf77a94a99e4f4f4ae/docs/transformers/llm.md)
- 학습에 쓰는 법: 메모리 작은 보드에서 큰 정책·리플레이를 mmap으로 열어 OOM 회피
- 함정: 디스크 IO로 지연이 튐 — 메모리 여유가 있으면 끈다

```
use_mmap: 内存不足时将权重写入磁盘, 手机上建议设成true
chunk: 限制每次最大处理的token数, 高于此值将分块运行
```

