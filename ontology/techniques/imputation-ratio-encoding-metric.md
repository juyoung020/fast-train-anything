# 설계벡터 낭비율(imputation ratio)·거리 상관으로 인코딩 품질 채점 (`imputation-ratio-encoding-metric`)

- 분류: `problem-structure`
- 병목: `iteration-count`, `sample-efficiency`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [jbussemaker/adsg-core](../../analyses/jbussemaker__adsg-core.md)

- 근거: [adsg_core/optimization/assign_enc/selector.py · EncoderSelector._get_imp_ratio](https://github.com/jbussemaker/adsg-core/blob/c8e01c2782c7f5cba8c622432f56c6019bab7474/adsg_core/optimization/assign_enc/selector.py), [adsg_core/optimization/assign_enc/encoding.py · Encoder.with_early_detect_high_imp_ratio](https://github.com/jbussemaker/adsg-core/blob/c8e01c2782c7f5cba8c622432f56c6019bab7474/adsg_core/optimization/assign_enc/encoding.py)
- 학습에 쓰는 법: 계층/조건부 행동공간에서 무효 행동 비율(=imputation ratio)을 지표로 두고 낮은 인코딩을 골라 샘플 효율을 높인다.
- 함정: imputation 비율이 커지면 최적화기가 같은 아키텍처를 중복 평가해 평가 예산을 낭비한다(그래서 조기 감지 예외 DetectedHighImpRatio로 후보를 빨리 버림)

