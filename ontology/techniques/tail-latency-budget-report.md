# Report mean/median/p95/max solve time and abnormal-status count against the control-cycle budget (`tail-latency-budget-report`)

- Category: `measurement`
- Bottleneck: `measurement-error`, `tail-latency`
- Repositories: 1

Also known as: Report mean, median, p95 and max solve time against the control-period budget together with the count of abnormal states

## Cases

### [meco-group/CCTA-impact-2026](../../analyses/meco-group__CCTA-impact-2026.md)

- Evidence: [alvik_mpc_tutorial/mpc.py · _benchmark](https://github.com/meco-group/CCTA-impact-2026/blob/415bf1aa33a5ad2141e480be68cc8b949379a965/alvik_mpc_tutorial/mpc.py)
- Use in training: Report policy/MPC inference latency as p95/max and failure count rather than the mean, and use it to judge submission limits (e.g. p99<50ms).
- Pitfalls: On a non-real-time OS the runtime fluctuates like noise (impact_tutorial README Step 3)

```
print(f"  min  {t.min():7.2f}   p95    {np.percentile(t,95):7.2f}   max {t.max():7.2f}")
print(f"  budget at {1/CONTROL_DT:.0f} Hz is {budget:.0f} ms -> "
      f"p95 uses {np.percentile(t,95)/budget*100:.1f}% of it")
print(f"  non-zero status: {sum(1 for s in statuses if s != 0)}/{n_cycles}")
```

