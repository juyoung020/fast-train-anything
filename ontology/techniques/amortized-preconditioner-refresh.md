# 비싼 전처리(행렬 역근·고유분해)를 N 스텝마다만 갱신, 시작 전엔 grafting 방법으로 (`amortized-preconditioner-refresh`)

- 분류: `optimizer-design`
- 병목: `algorithmic-complexity`, `compute-bound`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [facebookresearch/optimizers](../../analyses/facebookresearch__optimizers.md)

- 근거: [distributed_shampoo/distributed_shampoo.py · DistributedShampoo (precondition_frequency, start_preconditioning_step)](https://github.com/facebookresearch/optimizers/blob/2837ffc80e1b50f325821b53bd6d8ac8247dbae1/distributed_shampoo/distributed_shampoo.py), [distributed_shampoo/README.md · Step-by-Step Guide 2-3](https://github.com/facebookresearch/optimizers/blob/2837ffc80e1b50f325821b53bd6d8ac8247dbae1/distributed_shampoo/README.md)
- 학습에 쓰는 법: 2차·행렬 옵티마이저를 쓸 때 전처리 계산을 forward/backward 비용 대비 비율로 상환.
- 함정: README: 1부터 시작해 늘려라, 보통 수백~수천. start_preconditioning_step >= precondition_frequency (frequency=1 이면 -1)
- 함정: 갱신 주기를 늘려도 매 스텝 전처리 '적용' 비용은 남는다 — 그게 병목이면 이득 체감

