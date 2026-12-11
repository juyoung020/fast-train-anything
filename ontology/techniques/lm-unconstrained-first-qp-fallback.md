# LM 스텝은 촐레스키 무제약 먼저, 경계 위반 때만 웜스타트 QP (`lm-unconstrained-first-qp-fallback`)

- 분류: `gradient-based`
- 병목: `iteration-count`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [PineTreeLabs/archimedes](../../analyses/PineTreeLabs__archimedes.md)

- 근거: [src/archimedes/optimize/_lm.py · _compute_step](https://github.com/PineTreeLabs/archimedes/blob/5a5b82dc3ee82547c58667f68179136a9d0e2914/src/archimedes/optimize/_lm.py)
- 학습에 쓰는 법: 경계 있는 시뮬 파라미터 추정(sim-to-real 보정)에 쓰는 LM 구현 패턴
- 함정: QP 실패 시 단순 clip 으로 후퇴

```
L = np.linalg.cholesky(H_damped)
...
if not violates_bounds: return step
qp_solver.update(P=H_damped, q=grad, l=l_qp, u=u_qp)
qp_solver.warm_start(x=np.clip(step, l_qp, u_qp))
```

