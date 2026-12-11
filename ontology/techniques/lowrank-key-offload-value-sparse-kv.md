# 키 캐시 저랭크 압축 + 값 캐시 CPU offload + 스텝별 희소 KV 선택·즉석 복원 (`lowrank-key-offload-value-sparse-kv`)

- 분류: `kv-cache`
- 병목: `kv-cache-memory`, `memory-capacity`
- 사용 저장소: 1개

## 사례

### [ByteDance-Seed/ShadowKV](../../analyses/ByteDance-Seed__ShadowKV.md)

- 근거: [https://arxiv.org/abs/2410.21465 · ShadowKV](https://github.com/ByteDance-Seed/ShadowKV/blob/e51904cdeab7d4d34013370f09f2cf5fcd655e15/https://arxiv.org/abs/2410.21465), [README.md · test/eval_acc.py --method shadowkv](https://github.com/ByteDance-Seed/ShadowKV/blob/e51904cdeab7d4d34013370f09f2cf5fcd655e15/README.md)
- 효과: claim: 배치 최대 6배, 처리량 최대 3.04배; source: https://arxiv.org/abs/2410.21465; conditions: A100
- 학습에 쓰는 법: RL 장문 롤아웃에서 배치를 키워 생성 처리량을 올린다.
- 함정: 값 offload 는 PCIe 대역폭에 의존 — 선택 KV 수가 커지면 이득 감소

