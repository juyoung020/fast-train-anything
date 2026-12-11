# 선택적 역전파 — 정방향 손실 상위 keep(0.5) 비율 예제만 역전파, 학습 50~90% 구간에만 (`loss-based-selective-backprop`)

- 분류: `training-loop`
- 병목: `compute-bound`, `sample-efficiency`
- 사용 저장소: 1개

## 사례

### [mosaicml/composer](../../analyses/mosaicml__composer.md)

- 근거: [composer/algorithms/selective_backprop/selective_backprop.py · select_using_loss](https://github.com/mosaicml/composer/blob/6405188805a0054b4551ec49e4919c54c971d0e8/composer/algorithms/selective_backprop/selective_backprop.py)
- 학습에 쓰는 법: 쉬운 샘플의 역전파를 건너뜀.
- 함정: 선택용 정방향이 추가 비용 — scale_factor 로 입력을 줄여 싸게

