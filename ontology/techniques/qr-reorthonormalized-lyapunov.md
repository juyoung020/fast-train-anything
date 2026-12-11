# 접선 공간을 매 스텝 QR 로 재직교화하고 R 대각 로그 누적(리아푸노프 스펙트럼) (`qr-reorthonormalized-lyapunov`)

- 분류: `problem-structure`
- 병목: `numerical-drift`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [JuliaDynamics/DynamicalSystems.jl](../../analyses/JuliaDynamics__DynamicalSystems.jl.md)

- 근거: [test/benchmarks/qr_vs_staticqr.jl · lyapunovspectrum_normal](https://github.com/JuliaDynamics/DynamicalSystems.jl/blob/f5d5ad3ad6a6dc16a9a9ec3a7072071b3670b381/test/benchmarks/qr_vs_staticqr.jl)
- 학습에 쓰는 법: 학습된 동역학·정책 폐루프의 혼돈성(롤아웃 기울기 폭발 위험)을 리아푸노프 지수로 진단한다.

```
for i in 1:D
    λ[i] += log(abs(R[i, i]))
end
```

