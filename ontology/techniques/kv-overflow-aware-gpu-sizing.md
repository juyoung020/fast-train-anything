# KV 캐시 넘침(선점·재프리필)이 없을 최소 GPU 수로 실험을 쪼개 병렬 실행 (`kv-overflow-aware-gpu-sizing`)

- 분류: `scheduling-batching`
- 병목: `kv-cache-memory`, `tail-latency`
- 사용 저장소: 1개

## 사례

### [THUDM/slime](../../analyses/THUDM__slime.md)

- 근거: [docs/en/blogs/release_v0.1.0.md · Doing More Experiments with Fewer GPUs](https://github.com/THUDM/slime/blob/8ec3d9edd9d19ac08e989770dad502f9e3d4db89/docs/en/blogs/release_v0.1.0.md)
- 학습에 쓰는 법: GPU 를 늘려도 최장 샘플 디코딩 시간은 그대로이므로 512 GPU 실험 1개 대신 256 GPU 실험 2개
- 함정: 64k 응답이 32k 토큰 동안 밀려나면 96k 디코딩 비용 — 넘침은 꼬리 지연을 폭증시킴
- 함정: 학습 쪽은 파라미터의 18배 이상 메모리 → Megatron CPU Adam 으로 맞춤

