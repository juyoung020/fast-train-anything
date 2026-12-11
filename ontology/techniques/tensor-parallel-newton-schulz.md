# 텐서 병렬로 쪼갠 행렬의 직교화 — 분산 Frobenius 노름 all_reduce, duplicated/distributed 모드 (`tensor-parallel-newton-schulz`)

- 분류: `parallelism-model`
- 병목: `communication`, `compute-bound`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [NVIDIA-NeMo/Emerging-Optimizers](../../analyses/NVIDIA-NeMo__Emerging-Optimizers.md)

- 근거: [emerging_optimizers/orthogonalized_optimizers/muon_utils.py · newton_schulz_tp](https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/4679f85cc89645dccaf207254df7200b24d2c342/emerging_optimizers/orthogonalized_optimizers/muon_utils.py), [emerging_optimizers/orthogonalized_optimizers/muon_utils.py · distributed_normalize_p2](https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/4679f85cc89645dccaf207254df7200b24d2c342/emerging_optimizers/orthogonalized_optimizers/muon_utils.py)
- 학습에 쓰는 법: TP 로 쪼갠 QKV·MLP 가중치에 Muon 적용(Megatron Core 통합).
- 함정: distributed 모드는 작은 차원(직교화 차원)으로 샤딩돼야 함 — 긴 차원으로 쪼개면 계산 낭비
- 함정: 작은 노름 입력은 fp32 제곱합이 언더플로 → normalize_in_double

```
x_sq = x.double() if normalize_in_double else x
x_sq_sum = (x_sq * x_sq).sum()
torch.distributed.all_reduce(x_sq_sum, op=ReduceOp.SUM, group=group)
```

