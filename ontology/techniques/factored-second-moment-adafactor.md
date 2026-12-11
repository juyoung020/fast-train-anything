# 2차 모멘트를 행·열 벡터로 인수분해(min_dim_size_to_factor 이상), decay 0.8, 파라미터 스케일 곱 (`factored-second-moment-adafactor`)

- 분류: `optimizer-design`
- 병목: `optimizer-state-memory`
- 사용 저장소: 1개

## 사례

### [google-research/t5x](../../analyses/google-research__t5x.md)

- 근거: [t5x/adafactor.py · Adafactor (factored, v_row/v_col, decay_rate=0.8)](https://github.com/google-research/t5x/blob/2045b332cf19887885a74ef1bd6b2adb2a7ca634/t5x/adafactor.py)
- 학습에 쓰는 법: 옵티마이저 상태 메모리를 O(n+m) 으로

