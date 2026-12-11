# 레지스터·메모리 의존 그래프(DAG)의 최장 경로와 반복 간 의존 사이클 지연으로 지연 바운드 판정 (`loop-carried-dependency-analysis`)

- 분류: `diagnose`
- 병목: `instruction-throughput`, `latency-bound`
- 사용 저장소: 1개

## 사례

### [RRZE-HPC/OSACA](../../analyses/RRZE-HPC__OSACA.md)

- 근거: [osaca/semantics/kernel_dg.py · KernelDG.get_critical_path, KernelDG.check_for_loopcarried_dep](https://github.com/RRZE-HPC/OSACA/blob/5d67ec8dae26c1f9d2725ab76d342e7c374e2da4/osaca/semantics/kernel_dg.py)
- 학습에 쓰는 법: 누적합·적분기 루프가 LCD 바운드면 누산기를 여러 개로 나누고 마지막에 합친다
- 함정: 플래그 의존은 기본 무시(--consider-flag-deps)
- 함정: LCD 지연 > 포트 처리량이면 언롤·다중 누산기로 의존 사슬을 끊어야 빨라짐

```
longest_path = nx.algorithms.dag.dag_longest_path(self.dg, weight="latency")
# LCD 사이클은 가장 긴 것부터 색칠해 내보냄(export_graph)
```

