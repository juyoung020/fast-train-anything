# 성능 비교에서 두 표본 평균 차를 z 검정(95%, 1.645)으로 유의성 판정, 실행 전 gc.collect 2회, git sha·diff·플랫폼 기록 (`significance-tested-perf-compare`)

- 분류: `measurement`
- 병목: `measurement-error`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [Pyomo/pyomo](../../analyses/Pyomo__pyomo.md)

- 근거: [scripts/performance/compare.py · Result (z_threshold = 1.6448536269514722)](https://github.com/Pyomo/pyomo/blob/f5a9400141d36269810ce104f17e89fb9c95a912/scripts/performance/compare.py), [scripts/performance/main.py · getProjectInfo / getRunInfo / pytest_runtest_call (gc.collect)](https://github.com/Pyomo/pyomo/blob/f5a9400141d36269810ce104f17e89fb9c95a912/scripts/performance/main.py)
- 학습에 쓰는 법: 학습 스텝 속도 개선 판정을 단일 측정이 아니라 반복 표본의 유의성으로

```
#      stdev(x)**2 / card(x)  +  stdev(y)**2 / card(y) )
z_threshold = 1.6448536269514722  # 95%
```

