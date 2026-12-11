# 방향은 Shampoo, 크기(노름)는 Adam/SGD 업데이트에서 이식(grafting) (`learning-rate-grafting`)

- 분류: `optimizer-design`
- 병목: `developer-time`, `sample-efficiency`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [facebookresearch/optimizers](../../analyses/facebookresearch__optimizers.md)

- 근거: [distributed_shampoo/README.md · Features: Learning rate grafting](https://github.com/facebookresearch/optimizers/blob/2837ffc80e1b50f325821b53bd6d8ac8247dbae1/distributed_shampoo/README.md), [distributed_shampoo/preconditioner/adagrad_preconditioner_list.py · AdagradPreconditionerList](https://github.com/facebookresearch/optimizers/blob/2837ffc80e1b50f325821b53bd6d8ac8247dbae1/distributed_shampoo/preconditioner/adagrad_preconditioner_list.py)
- 학습에 쓰는 법: 기존 Adam lr 스케줄을 그대로 쓰며 Shampoo 방향만 얻는다 — 하이퍼파라미터 재탐색 최소화.
- 함정: 2차 모멘트만 grafting, 1차 모멘트는 별도. 고유값 보정판(SOAP)은 보통 grafting 불필요

