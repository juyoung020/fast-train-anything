# jbussemaker/GNC-SysML-v2-Demo — relevance: partial
commit `c62af23ed2189337068b2210ba9a0bba9e2a58fb` · MIT.
GNC 시스템 아키텍처 최적화(센서·컴퓨터·액추에이터 종류·개수·연결) 2목적 문제를 SysML v2 + ADORE로 구현(IEEE SYSCON 2026 논문 부속).
- `reference_optimization.py`: SBArchOpt GNC 참조 문제를 pymoo NSGA-II(pop 50, 20세대)로 풀어 파레토(질량 vs log10 고장률) 출력.
- `evaluator.py`: SysML 모델에서 질량·고장률 계산, 고장률은 [정상,고장] 조합 재귀 열거.
- 검증: SysML 구현 결과 = 참조 구현 결과(README). 속도 기법은 없음. 새 기법 id: nsga2-pareto.
출처: https://github.com/jbussemaker/GNC-SysML-v2-Demo/blob/c62af23ed2189337068b2210ba9a0bba9e2a58fb/reference_optimization.py , https://github.com/jbussemaker/GNC-SysML-v2-Demo/blob/c62af23ed2189337068b2210ba9a0bba9e2a58fb/README.md
