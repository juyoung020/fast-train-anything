# 목표 블록 수에서 레지스터 상한을 계산해 -maxrregcount와 __launch_bounds__에 박기 (`regcap-from-target-occupancy`)

- 분류: `registers-occupancy`
- 병목: `low-occupancy`, `register-pressure`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [shacklettbp/madrona](../../analyses/shacklettbp__madrona.md)

- 근거: [src/mw/cuda_exec.cpp · compileCode (max_registers = 65536 / numThreads / numBlocksPerSM)](https://github.com/shacklettbp/madrona/blob/86457089d677d94e2826613c8ba62d180b50ab41/src/mw/cuda_exec.cpp)
- 학습에 쓰는 법: 커널 하나가 occupancy 목표(예 256스레드×블록 k개/SM)를 지키도록 레지스터 예산을 공식으로 정함
- 함정: 상한이 낮으면 로컬 메모리 스필이 생김 — 설정 여러 개를 미리 컴파일해 노드별로 고르게 함(MADRONA_MWGPU_EXEC_CONFIG_FILE)

```
uint32_t max_registers = 65536 / cfg.numThreads / cfg.numBlocksPerSM;
max_registers -= max_registers % 8;            // 8 단위 할당
max_registers = max_registers > 255 ? 255 : max_registers;
postfix += "__launch_bounds__(" + numThreads + ", " + numBlocksPerSM + ")";
```

