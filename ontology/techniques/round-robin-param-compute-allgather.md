# 행렬 단위 업데이트 계산을 랭크별 라운드로빈 분담 후 all_gather (`round-robin-param-compute-allgather`)

- 분류: `parallelism-data`
- 병목: `communication`, `compute-bound`, `optimizer-state-memory`
- 사용 저장소: 2개 · 씨앗 목록에 없는 새 기법

다른 이름: 층 단위(layer-wise) 분산 옵티마이저 — 층을 DP 랭크에 나눠 전체 행렬로 업데이트 후 all_gatherv / 행렬 단위 업데이트 계산을 랭크별 라운드로빈 분담 후 all_gather

## 사례

### [KellerJordan/Muon](../../analyses/KellerJordan__Muon.md)

- 근거: [muon.py · Muon.step](https://github.com/KellerJordan/Muon/blob/f98f1cacc0263b04290753e32be8d498c1efc806/muon.py)
- 학습에 쓰는 법: 직교화처럼 행렬 전체가 필요한 업데이트를 N GPU 가 1/N 씩 나눠 계산해 옵티마이저 시간을 줄인다.
- 함정: 크기순 정렬은 같은 라운드의 all_gather 텐서 크기를 맞추려는 것 — 정렬 없으면 부하 불균형·형상 불일치
- 함정: grad 가 None 이어도 zeros 로 채워 집단통신 순서를 맞춤(건너뛰면 교착)
- 함정: 모든 랭크가 이미 같은 평균 기울기를 가진다고 가정(DDP all-reduce 이후)

```
params = sorted(params, key=lambda x: x.size(), reverse=True)
params_pad = params + [torch.empty_like(params[-1])] * (ws - len(params) % ws)
for base_i in range(len(params))[::ws]:
    if base_i + rank < len(params): ... p.add_(update, alpha=-lr)
    dist.all_gather(params_pad[base_i:base_i + ws], params_pad[base_i + rank])
```

### [NVIDIA-NeMo/Emerging-Optimizers](../../analyses/NVIDIA-NeMo__Emerging-Optimizers.md)

- 근거: [docs/primer/layerwise-distributed-optimizer.md · Layer-wise sharding](https://github.com/NVIDIA-NeMo/Emerging-Optimizers/blob/4679f85cc89645dccaf207254df7200b24d2c342/docs/primer/layerwise-distributed-optimizer.md)
- 학습에 쓰는 법: Muon/Shampoo 를 ZeRO 와 함께 쓸 때 층 단위로 소유권을 나눈다.
- 함정: 원소 단위 ZeRO 샤딩은 행렬 전체가 필요한 옵티마이저(Muon)와 맞지 않음 — 층 단위로 바꾸면 통신 크기가 가변(all_gatherv)

