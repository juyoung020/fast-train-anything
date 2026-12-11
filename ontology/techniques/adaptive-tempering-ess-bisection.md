# ESS 목표로 다음 템퍼링 지수를 이분법 선택 (`adaptive-tempering-ess-bisection`)

- 분류: `convergence-control`
- 병목: `iteration-count`, `sample-efficiency`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [nasa/SMCPy](../../analyses/nasa__SMCPy.md)

- 근거: [smcpy/smc/samplers.py · AdaptiveSampler.optimize_step / predict_ess_margin](https://github.com/nasa/SMCPy/blob/0dac0a73e678a6a106950d7344b79bac07ce01ea/smcpy/smc/samplers.py)
- 학습에 쓰는 법: 커리큘럼·난이도 스케줄을 고정 대신 "다음 단계의 유효 표본 수가 목표 비율 이상"이 되도록 자동 결정
- 함정: min_dphi 로 하한을 두지 않으면 사후분포가 뾰족할 때 단계 수 폭증

```
if not self._full_step_meets_target(phi_old, particles, target_ess):
    phi = bisect(self.predict_ess_margin, phi_old, 1,
                 args=(phi_old, particles, target_ess))
```

