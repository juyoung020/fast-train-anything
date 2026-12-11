# 잔차와 야코비안 평가를 분리(SplitResidualJacobian)해 선탐색 기각·수렴 완료 시 야코비안 계산 생략 (`split-residual-jacobian-newton`)

- 분류: `gradient-based`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [onurtuncer/Aetherion](../../analyses/onurtuncer__Aetherion.md)

- 근거: [Aetherion/ODE/RKMK/Core/Newton.h · SplitResidualJacobian](https://github.com/onurtuncer/Aetherion/blob/50611b6fa2c8e54343a89fd62c512cf1867628ee/Aetherion/ODE/RKMK/Core/Newton.h), [Aetherion/ODE/RKMK/Core/Newton.h · newton_loop](https://github.com/onurtuncer/Aetherion/blob/50611b6fa2c8e54343a89fd62c512cf1867628ee/Aetherion/ODE/RKMK/Core/Newton.h)
- 학습에 쓰는 법: 암시적 시뮬레이션·트림·MPC 뉴턴 풀이에서 백트래킹 선탐색과 최종 수렴 판정 시 값비싼 야코비안·선형풀이를 건너뛴다.
- 함정: report_step_norm=true(기본값)이면 이미 잔차 기준을 만족해도 dx_norm 보고를 위해 불필요한 야코비안과 QR 분해를 한 번 더 수행함

```
if (!opt.report_step_norm && r_norm <= opt.abs_tol + opt.rel_tol * res.r0_norm) {
    res.converged = true; return res;
}
if (!have_J) newton_jacobian<VecT, MatT>(eval, x, r, J);
```

