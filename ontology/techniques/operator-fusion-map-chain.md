# 연속된 호환 map 연산자를 한 작업으로 융합해 중간 블록 직렬화·객체 저장소 왕복을 없앰 (`operator-fusion-map-chain`)

- 분류: `preprocessing-reduction`
- 병목: `memory-roundtrip`, `preprocessing-cost`, `serialization`
- 사용 저장소: 1개

## 사례

### [ray-project/ray](../../analyses/ray-project__ray.md)

- 근거: [python/ray/data/_internal/logical/rules/operator_fusion.py · FuseOperators.apply / _fuse_map_operators_in_dag](https://github.com/ray-project/ray/blob/d5ddf42d2454b176738348b1df578e07b4a57979/python/ray/data/_internal/logical/rules/operator_fusion.py)
- 학습에 쓰는 법: 전처리 단계 여러 개를 한 함수로 합쳐 프로세스 간 직렬화를 한 번으로
- 함정: map 융합은 batch_size 정보를 잃어 repartition 융합을 먼저 해야 함(코드 TODO)
- 함정: 자원 요구(GPU·actor)나 동시성 설정이 다르면 융합 불가

```
# Do DFS fusion on compatible pairwise operators in two passes.
# In the first pass, only fuse back-to-back map operators together.
fused_dag = self._fuse_map_operators_in_dag(fused_dag)
```

