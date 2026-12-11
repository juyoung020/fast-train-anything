# 큰 파라미터를 max_preconditioner_dim 블록으로 쪼개고 작은 차원은 병합(merge_small_dims) (`blocked-preconditioner-max-dim`)

- 분류: `optimizer-design`
- 병목: `algorithmic-complexity`, `load-imbalance`, `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [facebookresearch/optimizers](../../analyses/facebookresearch__optimizers.md)

- 근거: [distributed_shampoo/utils/shampoo_utils.py · merge_small_dims](https://github.com/facebookresearch/optimizers/blob/2837ffc80e1b50f325821b53bd6d8ac8247dbae1/distributed_shampoo/utils/shampoo_utils.py), [distributed_shampoo/utils/shampoo_utils.py · multi_dim_split](https://github.com/facebookresearch/optimizers/blob/2837ffc80e1b50f325821b53bd6d8ac8247dbae1/distributed_shampoo/utils/shampoo_utils.py)
- 학습에 쓰는 법: 거대 층의 전처리를 고정 크기 블록으로 묶어 계산·메모리를 예측 가능하게.
- 함정: README: 너무 작으면 커널 지연, 너무 크면 O(n³) 역근과 부하 불균형 — 1024~8192 권장, 2의 배수
- 함정: 벡터는 dim 키우면 메모리 증가, 3차 이상 텐서는 감소

