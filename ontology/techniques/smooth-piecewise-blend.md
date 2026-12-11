# 구간식 모델(대기층) 경계를 3차 다항식으로 이어 매끄럽게, 마스크로 분기 제거 (`smooth-piecewise-blend`)

- 분류: `divergence`
- 병목: `branch-divergence`, `ill-conditioning`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [mdolab/openconcept](../../analyses/mdolab__openconcept.md)

- 근거: [openconcept/atmospherics/atmospherics_data.py · get_mask_arrays, compute_pressures](https://github.com/mdolab/openconcept/blob/6351bf43591c7e680418d349eafbaca747baaee1/openconcept/atmospherics/atmospherics_data.py)
- 학습에 쓰는 법: 표준대기·추력 곡선 같은 구간 모델을 미분 연속·분기 없이 GPU 커널에 넣는다
- 함정: 모든 분기를 다 계산하므로 연산량 증가(분기 없는 대신)

```
p_Pa += tropos_mask * (101325 * (1 - 0.0065 * h_m / 288.16) ** 5.2561)
p_Pa += strato_mask * (22632 * np.exp(-9.81 * (h_m - h_trans) / (288 * 216.65)))
p_Pa += smooth_mask * (a * h_m**3 + b * h_m**2 + c * h_m + d)
```

