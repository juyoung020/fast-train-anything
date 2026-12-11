# 혼합 이산 아키텍처 설계공간을 NSGA-II로 2목적(질량·고장률) 파레토 탐색 (`nsga2-pareto`)

- 분류: `multi-objective`
- 병목: `sample-efficiency`, `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [jbussemaker/GNC-SysML-v2-Demo](../../analyses/jbussemaker__GNC-SysML-v2-Demo.md)

- 근거: [reference_optimization.py · optimize_reference (get_nsga2(pop_size=50), termination n_gen=20)](https://github.com/jbussemaker/GNC-SysML-v2-Demo/blob/c62af23ed2189337068b2210ba9a0bba9e2a58fb/reference_optimization.py)
- 학습에 쓰는 법: 보상 가중치·하드웨어 구성처럼 이산 선택이 섞인 다목적 설계를 학습 전에 고를 때 NSGA-II로 파레토 후보를 만든다
- 함정: SysML 모델 평가(evaluator.py)는 모델 파일 로드·파싱이 매 평가 비용이라 평가 1회가 비싸다(추정)

