# 상수 최적화(BFGS, 8회, 재시작 2)를 매 반복이 아니라 확률 0.14 로만 (`constant-opt-probability`)

- 분류: `gradient-based`
- 병목: `iteration-count`, `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [astroautomata/PySR](../../analyses/astroautomata__PySR.md)

- 근거: [pysr/sr.py · optimize_probability=0.14, optimizer_iterations=8, optimizer_nrestarts=2, optimizer_algorithm='BFGS'](https://github.com/astroautomata/PySR/blob/a306393b1888d72fefab6c44b8ba3246a7c8fa67/pysr/sr.py)
- 학습에 쓰는 법: 구조 탐색과 연속 파라미터 미세조정을 섞을 때 비싼 내부 최적화는 확률적으로·짧게 돌린다.
- 함정: ncycles_per_iteration 을 크게 하면 상수 최적화가 드물어짐 → weight_optimize 로 돌연변이 형태로도 넣을 수 있음

