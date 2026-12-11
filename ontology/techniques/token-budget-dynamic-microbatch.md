# 마이크로배치를 샘플 수가 아닌 토큰 합 상한으로 나누고 DP 랭크 간 마이크로배치 수 맞추기 (`token-budget-dynamic-microbatch`)

- 분류: `scheduling-batching`
- 병목: `compute-bound`, `load-imbalance`, `memory-capacity`
- 사용 저장소: 1개

## 사례

### [verl-project/verl](../../analyses/verl-project__verl.md)

- 근거: [verl/utils/tensor/seqlen_balancing.py · rearrange_micro_batches](https://github.com/verl-project/verl/blob/bb7ae42ac4a935d43973ac60b1470db97e08dc49/verl/utils/tensor/seqlen_balancing.py), [docs/perf/perf_tuning.rst · Tuning for Dynamic Batch Size](https://github.com/verl-project/verl/blob/bb7ae42ac4a935d43973ac60b1470db97e08dc49/docs/perf/perf_tuning.rst)
- 학습에 쓰는 법: 응답 길이 편차가 큰 RL 배치에서 마이크로배치 크기 튜닝 없이 GPU 를 꽉 채운다
- 함정: ppo_max_token_len_per_gpu 는 최소 2×(최대 프롬프트+최대 응답)
- 함정: forward 전용(ref·logprob)·critic·RM 은 상한을 actor 의 2배 이상으로(어휘 헤드가 없거나 역전파 없음)

```
total_seqlen = seq_len_effective.sum().item()
num_micro_batches = min(num_groups, ceildiv(total_seqlen, max_token_len))
sync_micro_batch_count = dist.is_initialized() and same_micro_num_in_dp and dp_group is not None
```

