# 적흑 순서 SOR(색별 커널 2개, 제자리 갱신) + 거친 격자부터 다격자, 격자별 최적 이완계수 (`red-black-multigrid-sor`)

- 분류: `integrator-solver`
- 병목: `correctness-risk`, `iteration-count`
- 사용 저장소: 1개

## 사례

### [NVIDIA/physicsnemo](../../analyses/NVIDIA__physicsnemo.md)

- 근거: [physicsnemo/datapipes/benchmarks/darcy.py · Darcy2D.generate_batch (omega = min(2/(1+sin(pi/(n+1))), max_omega))](https://github.com/NVIDIA/physicsnemo/blob/9e5d1e171a883940ba3cd512cabbf3abf559bac1/physicsnemo/datapipes/benchmarks/darcy.py)
- 학습에 쓰는 법: Gauss-Seidel 을 GPU 병렬로 — 이웃 의존 없는 색끼리 동시 갱신
- 함정: 발산 판정(_DIVERGED_RESIDUAL) 시 샘플 버림

```
omega = min(2.0 / (1.0 + np.sin(np.pi / (multigrid_dim[1] + 1))), max_omega)
```

