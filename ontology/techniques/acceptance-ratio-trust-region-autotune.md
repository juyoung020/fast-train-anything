# 실제/예측 감소 비율 4구간으로 근접(trust-region) 가중치를 순수 함수로 자동 조정 (`acceptance-ratio-trust-region-autotune`)

- 분류: `convergence-control`
- 병목: `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [OpenSCvx/OpenSCvx](../../analyses/OpenSCvx__OpenSCvx.md)

- 근거: [openscvx/algorithms/autotuner/adaptive_proximal_weight.py · AdaptiveProximalWeight](https://github.com/OpenSCvx/OpenSCvx/blob/ea57f6f982c57c7576e7d9d1b820efdafc58d19d/openscvx/algorithms/autotuner/adaptive_proximal_weight.py), [openscvx/algorithms/autotuner/acceptance_ratio.py · AcceptanceRatioAutotuner](https://github.com/OpenSCvx/OpenSCvx/blob/ea57f6f982c57c7576e7d9d1b820efdafc58d19d/openscvx/algorithms/autotuner/acceptance_ratio.py), [openscvx/algorithms/scvx/penalized_trust_region.py · PenalizedTrustRegion (ep_tr=1e-4, ep_vc=1e-8)](https://github.com/OpenSCvx/OpenSCvx/blob/ea57f6f982c57c7576e7d9d1b820efdafc58d19d/openscvx/algorithms/scvx/penalized_trust_region.py)
- 학습에 쓰는 법: 학습률·KL 신뢰영역 조정에도 같은 구조(실제/예측 개선 비율로 확대·축소, 상하한) 적용 가능
- 함정: 가중치 갱신이 AlgorithmState pytree 위 순수 함수여야 while_loop 안에서 동작

```
gamma_1=2.0, gamma_2=0.5, eta_0=1e-2, eta_1=1e-1, eta_2=0.8,
lam_prox_min=1e-3, lam_prox_max=1e4
```

