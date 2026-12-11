# 가중치·KV 캐시를 mmap으로 두어 메모리 부족 시 디스크로 넘김 (`mmap-weights-low-memory`)

- 분류: `memory-saving`
- 병목: `memory-capacity`, `serialization`
- 사용 저장소: 2개

다른 이름: GGUF 가중치를 mmap 으로 매핑해 로드 시간·복사 제거 / 가중치·KV 캐시를 mmap으로 두어 메모리 부족 시 디스크로 넘김

## 사례

### [alibaba/MNN](../../analyses/alibaba__MNN.md)

- 근거: [docs/transformers/llm.md · use_mmap / kvcache_mmap / chunk](https://github.com/alibaba/MNN/blob/052fca7c26dc63138d83aabf77a94a99e4f4f4ae/docs/transformers/llm.md)
- 학습에 쓰는 법: 메모리 작은 보드에서 큰 정책·리플레이를 mmap으로 열어 OOM 회피
- 함정: 디스크 IO로 지연이 튐 — 메모리 여유가 있으면 끈다

```
use_mmap: 内存不足时将权重写入磁盘, 手机上建议设成true
chunk: 限制每次最大处理的token数, 高于此值将分块运行
```

### [ggml-org/llama.cpp](../../analyses/ggml-org__llama.cpp.md)

- 근거: [src/llama-mmap.cpp · llama_mmap::impl](https://github.com/ggml-org/llama.cpp/blob/2ce91a907516f72be176f3bd9eb39a578b033060/src/llama-mmap.cpp)
- 학습에 쓰는 법: 큰 체크포인트 평가를 여러 프로세스가 같은 페이지 캐시로 공유
- 함정: 페이지 폴트가 첫 추론에 몰린다(mlock 선택)

