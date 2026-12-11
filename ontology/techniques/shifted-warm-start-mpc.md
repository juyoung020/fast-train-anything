# 이전 해를 한 칸 밀어 다음 MPC 풀이 초기값으로 (`shifted-warm-start-mpc`)

- 분류: `warm-start-continuation`
- 병목: `iteration-count`, `tail-latency`
- 사용 저장소: 3개 · 씨앗 목록에 없는 새 기법

다른 이름: MPC 다음 풀이를 이전 해를 한 단계 당겨 웜 스타트 / 이전 해를 한 칸 밀고 마지막 값을 반복해 다음 주기 초기 추정으로 / 이전 해를 한 칸 밀어 다음 MPC 풀이 초기값으로

## 사례

### [JuliaControl/ModelPredictiveControl.jl](../../analyses/JuliaControl__ModelPredictiveControl.jl.md)

- 근거: [src/controller/transcription.jl · set_warmstart!](https://github.com/JuliaControl/ModelPredictiveControl.jl/blob/6542fb7638d9ff793c30af873b38ed64c6716592/src/controller/transcription.jl)
- 학습에 쓰는 법: RL 정책의 MPC 교사·안전 필터를 매 스텝 돌릴 때 시프트 웜스타트로 반복 수를 줄인다.
- 함정: 다중 슈팅·콜로케이션은 상태·대수변수·콜로케이션점 블록마다 따로 밀고 마지막 블록은 복제
- 함정: 실패 시 reset_optimizer 로 웜스타트 해제(주석: set_start_value.(nothing) 은 버그성)

```
Z̃s[1:(nΔU-nu)] .= @views mpc.Z̃[nu+1:nΔU]
Z̃s[(nΔU-nu+1):(nΔU)] .= 0
mpc.nϵ == 1 && (Z̃s[end] = mpc.Z̃[end])
JuMP.set_start_value.(Z̃var, Z̃s)
```

### [meco-group/CCTA-impact-2026](../../analyses/meco-group__CCTA-impact-2026.md)

- 근거: [alvik_mpc_tutorial/mpc.py · MPCSolver.solve](https://github.com/meco-group/CCTA-impact-2026/blob/415bf1aa33a5ad2141e480be68cc8b949379a965/alvik_mpc_tutorial/mpc.py)
- 학습에 쓰는 법: 학습 환경에서 MPC 기반 상대·교사를 롤아웃 매 스텝 돌릴 때 시프트 웜스타트로 반복 수를 줄이고, 실패 플래그면 즉시 리셋한다.
- 함정: 실패한 반복값으로 웜스타트하면 한 번의 실패가 이후 모든 주기를 망친다 → 실패 시 냉시작 추정으로 리셋

```
if ok:
    self._guess = (np.r_[vs[1:N], vs[N - 1]].reshape(1, N), ...
                   np.r_[xs[1:], xs[-1]].reshape(1, N + 1), ...)
else:
    # never seed the next solve from a failed iterate
    self._reset_guess(pose, goal, v_max)
```

### [meco-group/fatrop](../../analyses/meco-group__fatrop.md)

- 근거: [examples/ocp/quadrotor_mpc_example.cpp · set_warm_xk / set_warm_uk / enable_warm_start](https://github.com/meco-group/fatrop/blob/cdc9ee048d08fb7a3a9eb993b0dad1e595df7373/examples/ocp/quadrotor_mpc_example.cpp)
- 효과: claim: with warm starting solves take a handful of iterations; source: examples/ocp/quadrotor_mpc_example.cpp; conditions: 쿼드로터 Lie 모델 MPC 예제 주석, 수치 없음
- 학습에 쓰는 법: 롤아웃 중 매 스텝 최적화(MPC 교사, 안전 필터)는 이전 해를 시간 이동해 초기값으로
- 함정: OCP 객체는 한 번 만들고 매 제어 스텝 재사용(재구성 비용 회피)

```
ocp->set_warm_xk(k, xsol.data() + info.offsets_primal_x[k + 1]);
ocp->set_warm_xk(K - 1, xsol.data() + info.offsets_primal_x[K - 1]);
ocp->enable_warm_start(true);
```

