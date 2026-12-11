# torch.compile(fullgraph=True, dynamic=False)로 그래프 끊김·동적 shape 재컴파일 금지 (`torch-compile-fullgraph`)

- 분류: `jit-compilation`
- 병목: `python-overhead`, `recompilation`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [KellerJordan/modded-nanogpt](../../analyses/KellerJordan__modded-nanogpt.md)

- 근거: [train_gpt.py · main (torch.compile(model, dynamic=False, fullgraph=True))](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/train_gpt.py)
- 학습에 쓰는 법: 고정 shape 학습 스텝은 fullgraph로 묶어 그래프 끊김을 에러로 드러낸다.
- 함정: coordinate_descent_tuning 은 컴파일 30분이라 금지(train_gpt.py 주석).

