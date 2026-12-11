# 손실·복잡도 조건식(사용자 줄리아 함수)으로 조기 종료, timeout·max_evals 예산 (`early-stop-condition`)

- 분류: `convergence-control`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [astroautomata/PySR](../../analyses/astroautomata__PySR.md)

- 근거: [pysr/sr.py · early_stop_condition, timeout_in_seconds, max_evals](https://github.com/astroautomata/PySR/blob/a306393b1888d72fefab6c44b8ba3246a7c8fa67/pysr/sr.py)
- 학습에 쓰는 법: 학습을 고정 반복 대신 목표 지표·예산 조건으로 끊는다.

```
"f(loss, complexity) = (loss < 0.1) && (complexity < 10)"
```

