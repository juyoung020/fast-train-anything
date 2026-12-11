# 사영이 쉬운 제약 위에서 전진-후진 고정점 잔차에 L-BFGS 방향 + 선탐색(PANOC) (`panoc-lbfgs-forward-backward`)

- 분류: `gradient-based`
- 병목: `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [alphaville/optimization-engine](../../analyses/alphaville__optimization-engine.md)

- 근거: [rust/src/core/panoc/panoc_engine.rs · lbfgs_direction / compute_fpr / gradient_step](https://github.com/alphaville/optimization-engine/blob/e243d0992ba0b091287199ed8b4d3bc9a63fcf35/rust/src/core/panoc/panoc_engine.rs)
- 학습에 쓰는 법: 박스·볼 제약이 있는 정책 파라미터·행동 최적화(예: 샘플 기반 MPC 내부)에서 투영 경사 + 준뉴턴 가속.
- 함정: Lipschitz 상수가 바뀔 때마다 L-BFGS 버퍼를 reset 해야 한다(update_lipschitz_constant).

```
// fpr ← u - u_half_step
cache.lbfgs.update_hessian(&cache.gamma_fpr, u_current);
cache.direction_lbfgs.copy_from_slice(&cache.gamma_fpr);
cache.lbfgs.apply_hessian(&mut cache.direction_lbfgs);
```

