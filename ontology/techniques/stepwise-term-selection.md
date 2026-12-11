# 단계적 회귀·후진 제거(alpha_out 0.15)·최적 부분집합으로 PCE 항 수를 줄여 과적합·샘플 수 감소 (`stepwise-term-selection`)

- 분류: `model-reduction`
- 병목: `sample-efficiency`
- 사용 저장소: 1개

## 사례

### [nasa/UQPCE](../../analyses/nasa__UQPCE.md)

- 근거: [uqpce/pce/stats/model.py · stepwise_regression / backward_elimination / best_subset](https://github.com/nasa/UQPCE/blob/33b6435578e7f2fc4e2cc49c186ccf19a3a9616d/uqpce/pce/stats/model.py)
- 학습에 쓰는 법: 대리모델 특징·기저 선택을 통계 검정으로 줄여 필요한 시뮬 샘플 수를 낮춤
- 함정: 매 후보마다 solve_coeffs 재호출(정규방정식 반복)

