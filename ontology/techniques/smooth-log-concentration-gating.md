# 미량 화학종 하드 절단을 오버플로 없는 시그모이드 게이트와 해석적 로그 극한 미분으로 대체해 미분 가능한 평형 해석 지원 (`smooth-log-concentration-gating`)

- 분류: `differentiation`
- 병목: `correctness-risk`, `ill-conditioning`
- 사용 저장소: 1개

## 사례

### [nasa/cea](../../analyses/nasa__cea.md)

- 근거: [source/equilibrium.f90 · sigmoid_stable](https://github.com/nasa/cea/blob/62ecfcc64ce9b87461417c42b0aef437a77864eb/source/equilibrium.f90), [source/equilibrium.f90 · compute_nj_effective](https://github.com/nasa/cea/blob/62ecfcc64ce9b87461417c42b0aef437a77864eb/source/equilibrium.f90)
- 학습에 쓰는 법: 열화학 평형 솔버를 기울기 기반 설계 최적화·미분 가능 물리 시뮬레이터에 결합할 때 미량종 절단 지점의 비미분성과 언더플로 NaN을 제거한다.
- 함정: 기본값 smooth_truncation=.false.에서는 기존 하드 절단을 사용하며, 게이트 폭(truncation_width)이 너무 크면 미량종 기여가 왜곡되고 너무 작으면 기울기가 급격해짐

```
call sigmoid_stable(x, gate, gate_log)
nj_eff = exp(ln_nj) * gate
! g'/g = (1-g)/width avoids 0/0 when g underflows to zero
dln_nj_eff_dln_nj = 1.0d0 + (1.0d0 - gate)/width
```

