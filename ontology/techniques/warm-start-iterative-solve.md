# 반복 압력 풀이를 직전 해로 warm start, 허용오차·초기값엔 기울기 차단 (`warm-start-iterative-solve`)

- 분류: `warm-start-continuation`
- 병목: `iteration-count`
- 사용 저장소: 2개 · 씨앗 목록에 없는 새 기법

다른 이름: 매개변수 스윕에서 직전 평형 조성을 다음 점의 초기값으로(molesGuess) / 반복 압력 풀이를 직전 해로 warm start, 허용오차·초기값엔 기울기 차단

## 사례

### [CombustionToolbox/combustion_toolbox](../../analyses/CombustionToolbox__combustion_toolbox.md)

- 근거: [+combustiontoolbox/+equilibrium/@EquilibriumSolver/equilibriumGibbs.m · molesGuess, equilibriumGuess](https://github.com/CombustionToolbox/combustion_toolbox/blob/fe1c1c68db50fbd5788c0d860366ce9357889685/+combustiontoolbox/+equilibrium/@EquilibriumSolver/equilibriumGibbs.m)
- 학습에 쓰는 법: 연속 스텝 내부 풀이를 직전 해로 시작
- 함정: 0 몰 초기값은 로그 변수에서 발산 → 하한(tolMolesGuess)으로 올림

```
molesGuess(molesGuess < obj.tolMolesGuess) = obj.tolMolesGuess;
[N, NP] = obj.equilibriumGuess(N, NP, A0_T(:, index0), muRT(index0), NatomE, index0, indexGas_0, indexIons, NG, molesGuess);
```

### [dynamicslab/hydrogym](../../analyses/dynamicslab__hydrogym.md)

- 근거: [hydrogym/jax/solvers/channel_fd.py · ChannelFD._solve_bicgstab](https://github.com/dynamicslab/hydrogym/blob/11cf5773b7c39cdf866bc8caf385a0612337ec07/hydrogym/jax/solvers/channel_fd.py)
- 학습에 쓰는 법: 스텝 간 연속인 내부 풀이(압력·접촉)를 직전 해로 시작해 반복 수 감소
- 함정: 우변 0이면 lineax BiCGStab이 0/0 NaN → where로 0 반환하는 래퍼

```
atol = lax.stop_gradient(jnp.maximum(self.cfg.pressure_tol * jnp.linalg.norm(rhs.ravel()), _EPS_TINY))
p0 = lax.stop_gradient(p0)
```

