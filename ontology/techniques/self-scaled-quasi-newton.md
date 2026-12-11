# 자가 스케일 BFGS/Broyden(SSBFGS·SSBroyden) 밀집 역헤시안 + strong-Wolfe (`self-scaled-quasi-newton`)

- 분류: `gradient-based`
- 병목: `ill-conditioning`, `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [PINNeAPPle-Labs/PINNeAPPle](../../analyses/PINNeAPPle-Labs__PINNeAPPle.md)

- 근거: [pinneapple_neural/trainer/self_scaled_qn.py · self_scaled_parameters](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/78ab9dd54942c4f0fb6f090b25f0947aaf487681/pinneapple_neural/trainer/self_scaled_qn.py), [pinneapple_neural/trainer/self_scaled_qn.py · SelfScaledQuasiNewton](https://github.com/PINNeAPPle-Labs/PINNeAPPle/blob/78ab9dd54942c4f0fb6f090b25f0947aaf487681/pinneapple_neural/trainer/self_scaled_qn.py)
- 효과: claim: burgers 최종 손실 BFGS 4.25e-05 → SSBroyden 2.76e-06, 시간 22621.9 s → 543.1 s; source: benchmarks/_out/ssqn_paper_benchmarks.json; conditions: 5081 파라미터 MLP, 축소 예산
- 학습에 쓰는 법: 소형 PINN·시스템 식별·정책 증류 마무리 단계에서 Adam 후 SSBroyden으로 손실을 몇 자릿수 더 낮춤.
- 함정: H가 n×n 밀집이라 수천 파라미터 소형망 전용(메모리 n^2)
- 함정: 손실 감소가 오차(rel_l2) 감소로 이어지지 않은 결과가 같은 파일에 있음

```
H_{k+1} = (1/tau) * (H - (H y)(H y)^T / (y.H y) + phi * v v^T) + s s^T / (y.s)
# s.H^{-1}s is never formed by inverting H: since s = -alpha H g, it equals -alpha s.g
if not (tau > 0 and math.isfinite(tau) and math.isfinite(phi)):
    return 1.0, 1.0  # fall back to plain BFGS for this step
```

