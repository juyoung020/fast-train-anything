# OCP 를 to_function 으로 한 번 함수화해 매 주기 set_value+solve 재구성 비용 제거 (`compile-ocp-once-to-function`)

- 분류: `jit-compilation`
- 병목: `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [meco-group/CCTA-impact-2026](../../analyses/meco-group__CCTA-impact-2026.md)

- 근거: [alvik_mpc_tutorial/mpc.py · MPCSolver._build_function](https://github.com/meco-group/CCTA-impact-2026/blob/415bf1aa33a5ad2141e480be68cc8b949379a965/alvik_mpc_tutorial/mpc.py)
- 학습에 쓰는 법: MPC/궤적 최적화를 환경 안 교사·보상 계산기로 매 스텝 부를 때 OCP 를 고정 함수로 한 번 만들어 두고 인자만 바꿔 호출한다.
- 함정: grid="control" 은 마지막 열을 반복해 입력이 독립이 아니게 된다. 제어 입력은 grid="control-"(N 열)로 샘플해야 함
- 함정: to_function 이 안 되는 경우를 위해 solve() 경로로 자동 폴백

```
backend="function" compiles the OCP once via to_function() and warm-starts from the
previous solution (cheap, receding-horizon). backend="solve" calls set_value()+solve()
every cycle (simple, more per-call work).
```

