# VLM 영향계수 행렬(AIC)을 초기화 때 한 번 계산하고 옆미끄럼은 ±1° 차분 보정량을 선형 가산 (`precomputed-aic-linear-correction`)

- 분류: `model-reduction`
- 병목: `algorithmic-complexity`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [iff-gsc/LADAC](../../analyses/iff-gsc__LADAC.md)

- 근거: [aerodynamics/vlm_wing/interim_results/wingSetInterimResults.m · wingSetInterimResults (AIC_b, AIC_t, Delta_AIC_b_pos/neg, beta_infl=deg2rad(1))](https://github.com/iff-gsc/LADAC/blob/1a295a82ecdf70acfc296e959cc011cf12eedbf4/aerodynamics/vlm_wing/interim_results/wingSetInterimResults.m), [aerodynamics/vlm_wing/state/wingSetAeroState.m · AIC_b = AIC_b + Delta_AIC_b_pos * abs(beta_rot) / beta_infl](https://github.com/iff-gsc/LADAC/blob/1a295a82ecdf70acfc296e959cc011cf12eedbf4/aerodynamics/vlm_wing/state/wingSetAeroState.m)
- 학습에 쓰는 법: 비행 RL 환경의 공력 모델에서 무거운 영향계수를 미리 계산하고 상태 의존은 저차 보정으로 더해 스텝 비용을 행렬-벡터 곱 수준으로 만든다.
- 함정: 'Online update of AIC currently not supported' — 형상 변화(공탄성 대변형) 시 AIC 재계산 불가
- 함정: 옆미끄럼 의존을 1차 선형으로 근사 — 큰 beta 에서 오차(추정)
- 함정: 후류는 n_trail=1, 날개 길이 8배 고정 직선

```
[AIC_b_beta,AIC_t_beta] = wingGetAicMach( wing, wake, Ma, interim_results.beta_infl );
[AIC_b,AIC_t,AIC_Trefftz] = wingGetAicMach( wing, wake, Ma, 0 );
Delta_AIC_b_pos = AIC_b_beta - AIC_b;
```

