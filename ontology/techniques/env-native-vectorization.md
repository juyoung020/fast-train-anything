# If the env is is_vectorizable, batch reset/step num_parallel in one object instead of remote processes (`env-native-vectorization`)

- Category: `env-vectorization`
- Bottleneck: `communication`, `python-overhead`
- Repositories: 1

Also known as: If the environment is_vectorizable, reset/step a num_parallel batch in one object instead of remote processes

## Cases

### [tensorforce/tensorforce](../../analyses/tensorforce__tensorforce.md)

- Evidence: [tensorforce/execution/runner.py · environment.is_vectorizable(), reset(num_parallel=self.num_vectorized)](https://github.com/tensorforce/tensorforce/blob/b05defa283d8054d3165740c74c6604aa38c81d4/tensorforce/execution/runner.py)
- Use in training: If an environment supports batching, step several instances in one object without inter-process communication.

