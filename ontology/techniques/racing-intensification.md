# 경주(racing) — 도전자를 N=1,2,4… 인스턴스/시드로 두 배씩 늘리며 incumbent와 비교 (`racing-intensification`)

- 분류: `hyperparameter-optimization`
- 병목: `measurement-error`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [automl/SMAC3](../../analyses/automl__SMAC3.md)

- 근거: [smac/intensifier/intensifier.py · Intensifier.__iter__](https://github.com/automl/SMAC3/blob/841488796a82944b7c753c62eec3dfb74f72585e/smac/intensifier/intensifier.py)
- 학습에 쓰는 법: 잡음 큰 RL 학습 결과를 비교할 때 나쁜 설정은 시드 1개에서 바로 버리고 유망한 설정만 시드를 두 배씩 늘려 확인한다.
- 함정: max_config_calls(기본 3) 가 incumbent 평가 상한 — 잡음 큰 RL 은 시드 수를 늘려야 잘못된 incumbent 를 피함

```
# Configs in the queue are evaluated on N=(N*2) instances if they might be better than the incumbents
self._queue.append((config, 1))
```

