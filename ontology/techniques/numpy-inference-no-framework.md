# 학습은 PyTorch, 추론은 npz 가중치 + 순수 NumPy(의존성 제거) (`numpy-inference-no-framework`)

- 분류: `data-pipeline`
- 병목: `developer-time`, `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [peterdsharpe/NeuralFoil](../../analyses/peterdsharpe__NeuralFoil.md)

- 근거: [training/convert_all_pth_files_to_npz.py · pth → npz 변환](https://github.com/peterdsharpe/NeuralFoil/blob/987794104fd07fc279971451ce642e9b92b93b08/training/convert_all_pth_files_to_npz.py), [neuralfoil/main.py · np.load(nn_weights_dir / f"nn-{model_size}.npz")](https://github.com/peterdsharpe/NeuralFoil/blob/987794104fd07fc279971451ce642e9b92b93b08/neuralfoil/main.py)
- 학습에 쓰는 법: 학습된 대리모델을 CasADi·JAX·numpy 어디서나 쓰게 가중치만 배열로 내보낸다.

