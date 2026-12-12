# 파라미터를 고정 크기 청크로 묶어 통신·이동 단위로 쓰고 (`chunk-based-heterogeneous-placement`)

- 분류: `memory-saving`
- 병목: `memory-capacity`, `pcie-transfer`
- 사용 저장소: 1개

다른 이름: 파라미터를 고정 크기 청크로 묶어 통신·이동 단위로 쓰고, 워밍업 스텝 메모리 추적 → 다음 구간 비모델 메모리 예측으로 GPU 여유를 계산해 '가장 늦게 다시 쓰일 청크'부터 CPU로 축출, 다음 청크는 max_prefetch만큼 비동기 프리페치

## 사례

### [hpcaitech/ColossalAI](../../analyses/hpcaitech__ColossalAI.md)

- 근거: [colossalai/zero/gemini/placement_policy.py · AutoPlacementPolicy.evict_tensors / _sort_can_evict_chunks / StaticPlacementPolicy.get_prefetch_chunks](https://github.com/hpcaitech/ColossalAI/blob/5c50b03a0f770adb0accb193d1e44ba3f82bd0b4/colossalai/zero/gemini/placement_policy.py), [colossalai/zero/gemini/chunk/chunk.py · Chunk](https://github.com/hpcaitech/ColossalAI/blob/5c50b03a0f770adb0accb193d1e44ba3f82bd0b4/colossalai/zero/gemini/chunk/chunk.py)
- 학습에 쓰는 법: GPU 메모리가 빠듯한 단일 GPU 학습에서 '다음 사용 시점' 기준 축출(벨라디 근사)로 오프로드 비용 최소화.
- 함정: 워밍업 중엔 compute_list가 없어 프리페치 불가.
- 함정: 실행 순서가 스텝마다 다르면 예측이 틀린다.

```
max_cuda_non_model_data_per_period = self.mem_stats_collector.next_period_non_model_data_usage("cuda")
cuda_capacity *= self._steady_cuda_cap_ratio
total_cuda_model_data = cuda_capacity - max_cuda_non_model_data_per_period
...
to_free_chunks = self._sort_can_evict_chunks(tuple(to_free_chunks), compute_idx, tuple(compute_list))
```

