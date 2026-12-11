# 블록·함수 단위 torch.compile(전체 모델 대신 반복 블록) — 컴파일 시간 줄이고 같은 그래프 재사용 (`torch-compile-fullgraph`)

- 분류: `jit-compilation`
- 병목: `launch-overhead`, `memory-roundtrip`, `python-overhead`, `recompilation`
- 사용 저장소: 3개

다른 이름: torch.compile(fullgraph=True, dynamic=False)로 그래프 끊김·동적 shape 재컴파일 금지 / torch.compile(model) 한 줄 / 블록·함수 단위 torch.compile(전체 모델 대신 반복 블록) — 컴파일 시간 줄이고 같은 그래프 재사용

## 사례

### [KellerJordan/modded-nanogpt](../../analyses/KellerJordan__modded-nanogpt.md)

- 근거: [train_gpt.py · main (torch.compile(model, dynamic=False, fullgraph=True))](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/train_gpt.py)
- 학습에 쓰는 법: 고정 shape 학습 스텝은 fullgraph로 묶어 그래프 끊김을 에러로 드러낸다.
- 함정: coordinate_descent_tuning 은 컴파일 30분이라 금지(train_gpt.py 주석).

### [karpathy/nanoGPT](../../analyses/karpathy__nanoGPT.md)

- 근거: [train.py · compile = True / torch.compile(model)](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py)
- 효과: claim: ~250 → 135 ms/iter; source: README.md; conditions: GPT-2 124M, PyTorch 2.0 nightly
- 학습에 쓰는 법: 모든 PyTorch 학습의 첫 단계.
- 함정: CPU 실행 시 --compile=False 권장(README).

### [pytorch/torchtitan](../../analyses/pytorch__torchtitan.md)

- 근거: [torchtitan/distributed/local_compile.py · Function-scoped torch.compile registration](https://github.com/pytorch/torchtitan/blob/e5d06e9546f3abb5ed807706765b902e0e568fd8/torchtitan/distributed/local_compile.py)
- 효과: claim: FSDP 5,762 → FSDP+compile 6,667 TPS/GPU, 메모리 82.4→77.0 GiB; source: docs/benchmarks/llama3_h100_202412_torchtitan.md; conditions: Llama 3.1 8B, 8xH100
- 학습에 쓰는 법: 같은 블록이 반복되는 모델은 블록 하나만 컴파일해 재사용.

