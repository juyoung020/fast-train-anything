# max/min을 매끄러운 근사로 바꿔 기울기 연속 (`smooth-max-min-approximation`)

- 분류: `gradient-based`
- 병목: `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [turbo-sim/turboflow](../../analyses/turbo-sim__turboflow.md)

- 근거: [turboflow/math.py · smooth_maximum](https://github.com/turbo-sim/turboflow/blob/cd4b28be47ede0922389490ee755e9b26c9fb964/turboflow/math.py)
- 학습에 쓰는 법: 보상·제약·물리 모델의 max/min/clip을 미분 가능 시뮬이나 기울기 기반 최적화에 넣을 때 쓴다
- 함정: alpha가 작으면 원래 max와 값이 달라짐(정확도-매끄러움 절충)

```
if method == "logsumexp": return _smooth_max_logsumexp(x, np.abs(alpha), axis=0)
elif method == "boltzmann": return _smooth_max_boltzmann(x, np.abs(alpha), axis=0)
elif method == "p-norm": return _smooth_max_pnorm(x, np.abs(alpha), axis=0)
```

