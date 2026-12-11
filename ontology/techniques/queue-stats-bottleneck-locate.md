# 단계 사이 큐의 점유·대기 시간 통계로 병목 단계를 찾음(큐가 차면 뒤 단계, 비면 앞 단계가 병목) (`queue-stats-bottleneck-locate`)

- 분류: `diagnose`
- 병목: `dataloader-stall`, `measurement-error`
- 사용 저장소: 1개

## 사례

### [facebookresearch/spdl](../../analyses/facebookresearch__spdl.md)

- 근거: [docs/source/optimization_guide/stats.rst · queue stats / task stats](https://github.com/facebookresearch/spdl/blob/84fdf21ea03aa687436f824571b9555684502374/docs/source/optimization_guide/stats.rst)
- 학습에 쓰는 법: 수집·전처리·학습 단계 사이 큐 길이를 기록해 어느 쪽을 늘릴지 결정

