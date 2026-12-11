# 특이값 잔차 비율(r<1)이나 고정 개수(r≥1)로 절단 랭크 자동 결정 (`energy-truncation-rank`)

- 분류: `model-reduction`
- 병목: `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [ArnauMiro/pyLowOrder](../../analyses/ArnauMiro__pyLowOrder.md)

- 근거: [pyLOM/POD/wrapper.py · truncate (N = int(r) if r >= 1 else compute_truncation_residual(S, r))](https://github.com/ArnauMiro/pyLowOrder/blob/613ffcfb78cf0661c4c8d73ae6b0d643d658a09c/pyLOM/POD/wrapper.py)
- 학습에 쓰는 법: 대리모델 입력 차원을 에너지 기준으로 자르면 모델 크기와 학습 시간을 줄인다

