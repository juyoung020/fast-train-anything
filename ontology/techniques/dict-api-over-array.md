# Key-addressed state container backed by a numpy array; noise and updates as vector ops on .matrix (`dict-api-over-array`)

- Category: `memory-layout`
- Bottleneck: `python-overhead`
- Repositories: 1

Also known as: A state container accessed by key like a dict but backed by a numpy array - noise and updates as vector operations via .matrix

## Cases

### [nasa/progpy](../../analyses/nasa__progpy.md)

- Evidence: [src/progpy/utils/containers.py · DictLikeMatrixWrapper](https://github.com/nasa/progpy/blob/69d625fff76f554f83b43f4f3cc55d6b59eb0f0f/src/progpy/utils/containers.py), [src/progpy/prognostics_model.py · apply_process_noise (x.matrix += dt * np.random.normal(...))](https://github.com/nasa/progpy/blob/69d625fff76f554f83b43f4f3cc55d6b59eb0f0f/src/progpy/prognostics_model.py)
- Use in training: Name access for readability and arrays for batch operations in the same memory.
- Pitfalls: If the model's next_state returns a dict, there is a wrapping cost every step - the code checks with the first call and builds a wrapping function.

