# 물리 단위·길이·중첩·관계 사전을 행동 확률 마스크로 적용해 무효 후보 생성 차단 (`grammar-prior-action-masking`)

- 분류: `problem-structure`
- 병목: `sample-efficiency`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [WassimTenachi/PhySO](../../analyses/WassimTenachi__PhySO.md)

- 근거: [physo/physym/prior.py · PhysicalUnitsPrior / HardLengthPrior / PriorCollection](https://github.com/WassimTenachi/PhySO/blob/bfbfa88d5def09d3d0cd47f3e2252b5a25836721/physo/physym/prior.py)
- 학습에 쓰는 법: RL 행동 공간에 물리·문법 제약 마스크를 넣어 평가 낭비(무효 샘플)를 없앤다.
- 함정: 사전이 너무 강하면 정답 식을 배제할 수 있음

