# 비행 로그 최소제곱으로 단순화 동역학 계수 식별 (`system-id-from-flight-logs`)

- 분류: `model-reduction`
- 병목: `correctness-risk`
- 사용 저장소: 1개

## 사례

### [learnsyslab/crazyflow](../../analyses/learnsyslab__crazyflow.md)

- 근거: [crazyflow/dynamics/utils/identification.py · identification](https://github.com/learnsyslab/crazyflow/blob/e9d5f32243830e0c4d779fca11ee0e3051765486/crazyflow/dynamics/utils/identification.py), [tests/integration/dynamics/test_identification_pipeline.py · test_identification_pipeline](https://github.com/learnsyslab/crazyflow/blob/e9d5f32243830e0c4d779fca11ee0e3051765486/tests/integration/dynamics/test_identification_pipeline.py)
- 학습에 쓰는 법: 1차 원리 대신 실측으로 맞춘 저차 동역학을 쓰면 스텝이 싸지고 sim-to-real 간격도 준다.

