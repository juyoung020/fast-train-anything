# 후보 인코딩을 시간 상한 안에서 시험해 최적 인코더 자동 선택 (`encoder-auto-selection-timeboxed`)

- 분류: `algo-selection`
- 병목: `algorithmic-complexity`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [jbussemaker/adsg-core](../../analyses/jbussemaker__adsg-core.md)

- 근거: [adsg_core/optimization/assign_enc/selector.py · EncoderSelector._get_best_assignment_manager](https://github.com/jbussemaker/adsg-core/blob/c8e01c2782c7f5cba8c622432f56c6019bab7474/adsg_core/optimization/assign_enc/selector.py), [adsg_core/optimization/assign_enc/time_limiter.py · run_timeout](https://github.com/jbussemaker/adsg-core/blob/c8e01c2782c7f5cba8c622432f56c6019bab7474/adsg_core/optimization/assign_enc/time_limiter.py)
- 학습에 쓰는 법: 관측·행동 인코딩 후보(이산 행동 분해, 계층 행동)를 짧은 시간 상한 안에서 imputation 비율·정보 지수로 채점해 자동 선택하는 식으로 RL 설계 선택 비용을 줄인다.
- 함정: 스레드에 PyThreadState_SetAsyncExc로 KeyboardInterrupt를 주입해 죽이는 방식이라 C 확장 안에서는 즉시 멈추지 않는다
- 함정: gevent 몽키패치 환경과 비호환(코드가 명시적으로 RuntimeError)

```
encoding_timeout = .25  # sec
n_mat_max_eager = 1e3
assignment_manager = run_timeout(self.encoding_timeout, _instantiate_manager, encoder)
except (TimeoutError, MemoryError): continue
if imputation_ratio == 1. and distance_correlation >= .95: break
```

