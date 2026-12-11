# DLPack 으로 Warp↔JAX↔Torch 를 호스트 경유 없이 연결 (`zero-copy-framework-interop`)

- 분류: `data-pipeline`
- 병목: `memory-roundtrip`, `pcie-transfer`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [LuoXueling/MechFoundry](../../analyses/LuoXueling__MechFoundry.md)

- 근거: [src/warp_wrapper/core/jax_amg_solver.py · module docstring (via DLPack ... never stage through host memory)](https://github.com/LuoXueling/MechFoundry/blob/5eced5ab9c72b147e44f35c471da7c54415e564e/src/warp_wrapper/core/jax_amg_solver.py)
- 학습에 쓰는 법: 시뮬(Warp)·학습(Torch/JAX) 프레임워크를 섞을 때 텐서를 DLPack 으로 넘겨 GPU 상주를 유지한다.
- 함정: JAX 가 GPU 메모리를 선점하지 않도록 XLA_PYTHON_CLIENT_PREALLOCATE 류 설정 필요(README)

