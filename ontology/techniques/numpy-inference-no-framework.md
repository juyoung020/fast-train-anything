# Train in PyTorch, infer with npz weights + pure NumPy (no dependency) (`numpy-inference-no-framework`)

- Category: `data-pipeline`
- Bottleneck: `developer-time`, `python-overhead`
- Repositories: 1

Also known as: Train in PyTorch, infer with npz weights + pure NumPy (dependency removal)

## Cases

### [peterdsharpe/NeuralFoil](../../analyses/peterdsharpe__NeuralFoil.md)

- Evidence: [training/convert_all_pth_files_to_npz.py · pth -> npz conversion](https://github.com/peterdsharpe/NeuralFoil/blob/987794104fd07fc279971451ce642e9b92b93b08/training/convert_all_pth_files_to_npz.py), [neuralfoil/main.py · np.load(nn_weights_dir / f"nn-{model_size}.npz")](https://github.com/peterdsharpe/NeuralFoil/blob/987794104fd07fc279971451ce642e9b92b93b08/neuralfoil/main.py)
- Use in training: Export only the weights as arrays so a trained surrogate can be used from CasADi, JAX or numpy.

