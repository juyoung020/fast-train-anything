# flatten — 모든 파라미터를 한 벡터로 이어 내부 변환을 큰 단일 배열에 적용(작은 텐서 다수의 커널 호출 감소) (`flatten-params-single-vector`)

- 분류: `memory-layout`
- 병목: `launch-overhead`
- 사용 저장소: 1개

## 사례

### [google-deepmind/optax](../../analyses/google-deepmind__optax.md)

- 근거: [optax/transforms/_layouts.py · flatten](https://github.com/google-deepmind/optax/blob/c285edbf5f66c6a99758dda3e8a75513b6dd1cc5/optax/transforms/_layouts.py)
- 학습에 쓰는 법: 작은 MLP 정책망 Adam 갱신을 단일 커널로.
- 함정: 매 스텝 concatenate/reshape 복사 — XLA 가 융합 못 하면 메모리 왕복 증가
- 함정: 행렬 구조가 필요한 옵티마이저(Muon·Shampoo)엔 쓸 수 없음

