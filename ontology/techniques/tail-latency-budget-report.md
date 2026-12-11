# 제어 주기 예산 대비 평균·중앙·p95·최대 풀이 시간과 비정상 상태 수를 함께 보고 (`tail-latency-budget-report`)

- 분류: `measurement`
- 병목: `measurement-error`, `tail-latency`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [meco-group/CCTA-impact-2026](../../analyses/meco-group__CCTA-impact-2026.md)

- 근거: [alvik_mpc_tutorial/mpc.py · _benchmark](https://github.com/meco-group/CCTA-impact-2026/blob/415bf1aa33a5ad2141e480be68cc8b949379a965/alvik_mpc_tutorial/mpc.py)
- 학습에 쓰는 법: 정책·MPC 추론 지연을 평균이 아닌 p95/최대와 실패 수로 보고해 제출 제한(예 p99<50ms) 판정에 쓴다.
- 함정: 실시간 아닌 OS 에서는 런타임이 잡음처럼 흔들린다(impact_tutorial README Step 3)

```
print(f"  min  {t.min():7.2f}   p95    {np.percentile(t,95):7.2f}   max {t.max():7.2f}")
print(f"  budget at {1/CONTROL_DT:.0f} Hz is {budget:.0f} ms -> "
      f"p95 uses {np.percentile(t,95)/budget*100:.1f}% of it")
print(f"  non-zero status: {sum(1 for s in statuses if s != 0)}/{n_cycles}")
```

