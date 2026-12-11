# 모든 랭크에 복제된 텐서(DDP 파라미터 등)는 쓰기 부하가 가장 작은 랭크 하나에 배정해 분산 저장 (`replicated-tensor-dedup-save`)

- 분류: `postprocessing-reduction`
- 병목: `communication`, `load-imbalance`, `network-bandwidth`, `postprocessing-cost`
- 사용 저장소: 2개

다른 이름: 데이터 병렬 복제 텐서는 한 랭크만 저장(전역 계획에서 중복 제거) + 저장 계획 캐시 / 모든 랭크에 복제된 텐서(DDP 파라미터 등)는 쓰기 부하가 가장 작은 랭크 하나에 배정해 분산 저장

## 사례

### [ByteDance-Seed/ByteCheckpoint](../../analyses/ByteDance-Seed__ByteCheckpoint.md)

- 근거: [bytecheckpoint/planner/default_planner.py · create_global_plan (dedup_tensors) / create_plan_cache_key / cache_plan_meta](https://github.com/ByteDance-Seed/ByteCheckpoint/blob/6f00167c153f3e65a67240aaa5ef4850a1c740fd/bytecheckpoint/planner/default_planner.py)
- 학습에 쓰는 법: 매 저장마다 하는 전역 계획 수립(집합 통신)과 중복 쓰기를 없앤다.
- 함정: 모델 구조·샤딩이 바뀌면 계획 캐시 키가 달라져야 함(state_dict 기반 키)

### [meta-pytorch/torchsnapshot](../../analyses/meta-pytorch__torchsnapshot.md)

- 근거: [torchsnapshot/partitioner.py · partition_write_reqs / _assign_to_rank_with_least_load](https://github.com/meta-pytorch/torchsnapshot/blob/271ba4ee23217ad3a9a3afb67aca073ee2eba26c/torchsnapshot/partitioner.py)
- 학습에 쓰는 법: 데이터 병렬 체크포인트에서 같은 가중치를 N 번 쓰지 말고 랭크들이 나눠 쓴다

```
"""Given a list of write loads for each rank, assign new write load to rank with smallest load."""
chosen_rank = min(ranks_to_choose, key=lambda rank: rank_to_size[rank])
```

