# 실패 평가(숨은 제약)를 분류기로 예측해 유효 확률로 획득 제약 (`hidden-constraint-pov`)

- 분류: `surrogate-optimization`
- 병목: `sample-efficiency`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [jbussemaker/SBArchOpt](../../analyses/jbussemaker__SBArchOpt.md)

- 근거: [sb_arch_opt/algo/arch_sbo/hc_strategy.py · PredictionHCStrategy / RandomForestClassifier / get_hc_strategy(kpls_n_dim=10, min_pov=.25)](https://github.com/jbussemaker/SBArchOpt/blob/b78705044ad45653e5e77d2f0e1dda67581d6096/sb_arch_opt/algo/arch_sbo/hc_strategy.py)
- 학습에 쓰는 법: 발산·NaN으로 끝나는 학습 설정(HPO)을 분류기로 미리 걸러 GPU 시간을 아낀다.
- 함정: 클래스가 하나뿐이면 분류기 학습 불가 — 코드가 별도 처리
- 함정: 대안 RejectionHCStrategy(실패점 버림)·GlobalWorstReplacement(최악값 대입)는 정보 손실/대리모델 왜곡

```
pov = self.predictor.evaluate_probability_of_validity(x)
pov = np.clip(pov, 0, 1)
return self.min_pov-pov            # 획득 문제의 부등식 제약
...
return 1-((1-f_infill).T*pov).T     # 또는 목적을 PoV 로 가중
```

