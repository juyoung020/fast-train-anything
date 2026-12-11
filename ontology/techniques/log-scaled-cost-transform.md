# 비용을 [0,1] 선형 스케일 후 로그 변환해 대리모델 학습 (`log-scaled-cost-transform`)

- 분류: `surrogate-optimization`
- 병목: `ill-conditioning`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [automl/SMAC3](../../analyses/automl__SMAC3.md)

- 근거: [smac/runhistory/encoder/log_scaled_encoder.py · RunHistoryLogScaledEncoder.transform_response_values](https://github.com/automl/SMAC3/blob/841488796a82944b7c753c62eec3dfb74f72585e/smac/runhistory/encoder/log_scaled_encoder.py)
- 학습에 쓰는 법: 손실·학습시간처럼 여러 자릿수에 걸친 목표는 로그 스케일로 바꿔 대리모델이 좋은 영역을 세밀하게 구분하게 한다.
- 함정: min_y 를 퍼센타일 차이만큼 낮추고 VERY_SMALL_NUMBER 를 빼서 log(0) 방지

```
values = (values - min_y) / (self._max_y - min_y)
return np.log(values)
```

