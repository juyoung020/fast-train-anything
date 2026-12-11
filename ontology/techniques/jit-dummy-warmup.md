# 실시간 루프 진입 전 더미 입력으로 모든 Numba JIT 함수를 사전 컴파일(warm-up) (`jit-dummy-warmup`)

- 분류: `jit-compilation`
- 병목: `recompilation`, `tail-latency`
- 사용 저장소: 1개

## 사례

### [flight-test-engineering/PSim-RCAM](../../analyses/flight-test-engineering__PSim-RCAM.md)

- 근거: [main.py · compile_numba_functions](https://github.com/flight-test-engineering/PSim-RCAM/blob/4df5641a8ec659a9546147a421f1d549d87cae07/main.py)
- 학습에 쓰는 법: JIT 컴파일러 기반 시뮬레이터의 벤치마크·실시간 제어·초기 롤아웃 전에 실제와 동일한 타입으로 한 번 호출해 컴파일 스파이크를 분리한다.
- 함정: 더미 입력의 dtype·차원(예: int vs float)이 실제 루프와 다르면 본 루프에서 재컴파일이 발생함

```
def compile_numba_functions(acp:jitclass)->None:
    dummy_state = physics.FDMState()
    _ = physics.RCAM_model(dummy_state, acp)
```

