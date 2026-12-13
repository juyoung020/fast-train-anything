# Choose the accuracy-speed tradeoff from 8 model size tiers (`model-size-ladder`)

- Category: `measurement`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Choose the accuracy-speed tradeoff with 8 model sizes

## Cases

### [peterdsharpe/NeuralFoil](../../analyses/peterdsharpe__NeuralFoil.md)

- Evidence: [neuralfoil/main.py · model_size ("xxsmall" … "xxxlarge", nn-*.npz)](https://github.com/peterdsharpe/NeuralFoil/blob/987794104fd07fc279971451ce642e9b92b93b08/neuralfoil/main.py), [benchmarking/speed_benchmark.py · model_size loop, time_function(desired_runtime=1), n_runs=100000](https://github.com/peterdsharpe/NeuralFoil/blob/987794104fd07fc279971451ce642e9b92b93b08/benchmarking/speed_benchmark.py)
- Use in training: Use a small surrogate early in training and a large one later (a multi-fidelity curriculum).

