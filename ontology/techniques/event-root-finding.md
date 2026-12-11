# 이벤트 함수 부호 변화 감지 후 brentq 로 정확한 불연속 시점 탐색 (`event-root-finding`)

- 분류: `convergence-control`
- 병목: `correctness-risk`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [simupy/simupy](../../analyses/simupy__simupy.md)

- 근거: [simupy/block_diagram.py · DEFAULT_EVENT_FINDER = brentq / collect_integrator_results](https://github.com/simupy/simupy/blob/1c2c43af5d2363b8e85628a0681d2598ee00dd00/simupy/block_diagram.py)
- 학습에 쓰는 법: 정확도가 필요한 검증용 시뮬(충돌 시점)에서만 사용, 학습용 대량 시뮬은 고정 스텝+마스크가 유리
- 함정: xtol 2e-12 기본 — 이벤트가 잦은 시스템(접촉)은 근 탐색 비용이 지배(추정)

```
if np.any(np.sign(prev_events) != np.sign(events)) & (...):
```

