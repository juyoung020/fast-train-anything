# 배치를 메모리에 캐시해 로딩 비용 0 일 때의 학습 속도(상한)를 먼저 재고 최적화 여지를 판단 (`cache-upper-bound-headspace`)

- 분류: `diagnose`
- 병목: `dataloader-stall`, `measurement-error`
- 사용 저장소: 1개

## 사례

### [facebookresearch/spdl](../../analyses/facebookresearch__spdl.md)

- 근거: [docs/source/optimization_guide/headspace_analysis.rst · headspace analysis](https://github.com/facebookresearch/spdl/blob/84fdf21ea03aa687436f824571b9555684502374/docs/source/optimization_guide/headspace_analysis.rst)
- 학습에 쓰는 법: RL 에서도 고정 관측 배치로 학습 스텝만 돌려 데이터·env 쪽 개선 상한을 먼저 계산

