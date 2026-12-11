# 몰수·온도를 로그 공간에서 갱신하고 주성분·미량종 변동 상한으로 해석적 감쇠 계수 lambda를 산출해 선탐색 재평가 없이 양수성 보장 (`log-space-damped-newton`)

- 분류: `convergence-control`
- 병목: `ill-conditioning`, `iteration-count`
- 사용 저장소: 1개

## 사례

### [nasa/cea](../../analyses/nasa__cea.md)

- 근거: [source/equilibrium.f90 · EqSolver_compute_damped_update_factor](https://github.com/nasa/cea/blob/62ecfcc64ce9b87461417c42b0aef437a77864eb/source/equilibrium.f90)
- 학습에 쓰는 법: 양수 제약이 있는 농도·온도·압력 비선형 평형 풀이에서 추가 잔차 평가(백트래킹) 없이 발산과 음수 농도를 막는다.
- 함정: 감쇠 계수가 지나치게 보수적이면 해에서 먼 초기 구간에서 수렴 반복이 늘 수 있음

```
l1_denom = max(5.0d0*abs(dln_T), 5.0d0*abs(dln_n))
if (l1_denom > 2.0d0) lambda1 = 2.0d0/l1_denom
lambda = min(1.0d0, lambda1, lambda2)
```

