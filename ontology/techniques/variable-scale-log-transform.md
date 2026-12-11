# 변수 스케일 지정 + 양수 변수 로그 변환 (`variable-scale-log-transform`)

- 분류: `convergence-control`
- 병목: `ill-conditioning`, `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [peterdsharpe/AeroSandbox](../../analyses/peterdsharpe__AeroSandbox.md)

- 근거: [aerosandbox/optimization/opti.py · Opti.variable (scale, log_transform → var = np.exp(log_scale * x), 경계는 var/scale)](https://github.com/peterdsharpe/AeroSandbox/blob/edad83dd8bb6108dbb1b54aa76a6b34695844613/aerosandbox/optimization/opti.py)
- 학습에 쓰는 법: 크기 범위가 몇 자리씩 다른 물리 파라미터(질량·면적·출력)는 로그 공간에서 최적화·학습한다.
- 함정: docstring - IPOPT 는 이론상 스케일 불변이지만 부동소수 정밀도 때문에 스케일 불량 문제는 실제로 풀기 어렵다

```
if not log_transform:
    var = scale * super().variable(n_vars)
else:
    log_scale = scale / init_guess
    log_var = log_scale * super().variable(n_vars)
    var = np.exp(log_var)
```

