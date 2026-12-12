# RaggedShard — 연속 메모리 기준으로 장치별 비율(local_units)과 접두 차원(dims)을 지정해 원소·행·블록 단위 비대칭 샤딩 (`ragged-block-sharding`)

- 분류: `parallelism-data`
- 병목: `communication`, `load-imbalance`
- 사용 저장소: 1개

다른 이름: RaggedShard — 연속 메모리 기준으로 장치별 비율(local_units)과 접두 차원(dims)을 지정해 원소·행·블록 단위 비대칭 샤딩, redistribute·원소별 연산·축소(AdamW, clip_grad_norm_) 그대로 지원

## 사례

### [volcengine/veScale](../../analyses/volcengine__veScale.md)

- 근거: [docs/texts/raggedshard.md · RaggedShard(Placement)](https://github.com/volcengine/veScale/blob/d9a2957b94647b0cf1e840fe32ee274d4eb930fc/docs/texts/raggedshard.md), [vescale/dtensor/_redistribute.py · redistribute](https://github.com/volcengine/veScale/blob/d9a2957b94647b0cf1e840fe32ee274d4eb930fc/vescale/dtensor/_redistribute.py)
- 학습에 쓰는 법: 블록 단위 양자화(FP8 블록 스케일)나 행렬 단위 옵티마이저(Muon)를 FSDP와 함께 쓸 때 샤드 경계를 블록에 맞춘다.
- 함정: 대칭 Shard보다 통신 패턴이 복잡 — 블록 양자화·Muon처럼 블록 경계가 중요한 옵티마이저용.

```
class RaggedShard(Placement):
    dims: tuple[int, ...]
    local_units: tuple[int, ...]   # e.g. (1, 2, 1, 1) -> 20%/40%/20%/20%
```

