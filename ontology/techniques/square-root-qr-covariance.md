# 공분산을 직접 더하지 않고 제곱근 인자 QR 로 합·조건부 역전(수치 안정) (`square-root-qr-covariance`)

- 분류: `precision`
- 병목: `ill-conditioning`, `numerical-drift`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [pnkraemer/probdiffeq](../../analyses/pnkraemer__probdiffeq.md)

- 근거: [probdiffeq/util/cholesky_util.py · revert_conditional / sum_of_sqrtm_factors](https://github.com/pnkraemer/probdiffeq/blob/95113e29514a430c53dbb4c7dd66633b1fcaef66/probdiffeq/util/cholesky_util.py)
- 학습에 쓰는 법: 칼만 필터·불확실성 전파를 FP32 로 돌려야 할 때 공분산 대신 제곱근 인자를 전파해 양정치성 손실 방지
- 함정: 모듈 내부는 오른쪽 제곱근(A=RᵀR), 나머지 패키지는 왼쪽(A=LLᵀ) — 혼용 주의(모듈 경고문)

```
def revert_conditional(R_X_F, R_X, R_YX, *, solve_triu):
    # (R_Y, (R_{X|Y}, G)) = Phi(R_X, R_XF, R_{Y|X})
```

