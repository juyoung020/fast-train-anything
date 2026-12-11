# 어텐션과 FFN(MoE)을 다른 GPU 무리로 분리하고 3단계 마이크로배치 파이프라인으로 RDMA 왕복을 숨김 (`attention-ffn-disaggregation`)

- 분류: `parallelism-model`
- 병목: `communication`, `kv-cache-memory`, `tensor-core-underuse`
- 사용 저장소: 1개

## 사례

### [stepfun-ai/StepMesh](../../analyses/stepfun-ai__StepMesh.md)

- 근거: [README.md · AFTensorWorker.PushPull / AFTensorServer.GetBatch·Respond](https://github.com/stepfun-ai/StepMesh/blob/1a668434ee7494138ac67e48981fb700e6548305/README.md), [https://arxiv.org/abs/2507.19427 · AFD 3-stage pipeline](https://github.com/stepfun-ai/StepMesh/blob/1a668434ee7494138ac67e48981fb700e6548305/https://arxiv.org/abs/2507.19427)
- 효과: claim: 4,039 tok/GPU/s (BF16 어텐션 3,321); source: https://arxiv.org/abs/2507.19427; conditions: 4K, FP8
- 학습에 쓰는 법: RL 롤아웃 대량 디코드에서 어텐션(메모리)·FFN(계산)을 각자 맞는 하드웨어로.
- 함정: 층당 272us 예산 안에 RDMA 왕복이 들어가야 함 — 통신 지연이 곧 처리량

```
50ms TPOT → 단계당 16.6ms, 61층 → 층당 약 272us 예산
배치 6,144 = 마이크로배치 3 x 2,048
```

