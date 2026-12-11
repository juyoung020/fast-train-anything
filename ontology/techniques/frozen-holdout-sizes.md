# 튜닝 전에 보류 문제 크기 6개를 고정하고, 튜닝이 끝난 뒤에만 측정해 과적합 여부를 확인 (`frozen-holdout-sizes`)

- 분류: `measurement`
- 병목: `measurement-error`
- 사용 저장소: 1개

## 사례

### [dietmarwo/SQP-craft](../../analyses/dietmarwo__SQP-craft.md)

- 근거: [docs/performance-30/RESULTS.md · All six held-out sizes were frozen before tuning](https://github.com/dietmarwo/SQP-craft/blob/912875425e277750b42ccba992d4561e8d4a0da2/docs/performance-30/RESULTS.md)
- 효과: claim: held-out 1.15x-1.45x; source: docs/performance-30/RESULTS.md; conditions: orbit 30/48, separable 96/192, restoration 48/96
- 학습에 쓰는 법: 학습 속도 최적화도 튜닝에 쓰지 않은 env 수와 모델 크기로 다시 재서, 특정 설정에만 맞춘 것이 아닌지 확인한다.

