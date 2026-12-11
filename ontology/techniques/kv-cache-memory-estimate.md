# GGUF 헤더·명령줄로 가중치/KV(토큰당 바이트×컨텍스트)/계산 버퍼 추정 (`kv-cache-memory-estimate`)

- 분류: `diagnose`
- 병목: `kv-cache-memory`, `memory-capacity`
- 사용 저장소: 1개

## 사례

### [shanselman/gputaskman](../../analyses/shanselman__gputaskman.md)

- 근거: [src/gputaskman/llm.py · KV_TYPE_BYTES, kv_per_token, _LLAMA_BUF, _OLLAMA_BUF](https://github.com/shanselman/gputaskman/blob/3f76e8143639486f7d7e719cf102775b1ced11fb/src/gputaskman/llm.py)
- 학습에 쓰는 법: LLM 기반 정책·보상모델을 같은 GPU 에 올릴 때 KV 캐시 = 층·헤드·dtype·컨텍스트로 미리 계산해 배치·컨텍스트 상한을 정한다.
- 함정: 런타임 로그(buffer size)가 있으면 추정보다 그 값을 우선

```
elems = main.kv_bytes_per_token(1.0)  # K+V elements per token
v.kv_per_token = int(elems * (KV_TYPE_BYTES.get(ctk, 2) + KV_TYPE_BYTES.get(ctv, 2)) / 2)
```

