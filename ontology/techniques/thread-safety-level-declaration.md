# Problems and algorithms declare thread-safety levels; Python objects are none → process islands chosen instead of thread islands (`thread-safety-level-declaration`)

- Category: `cpu-parallel`
- Bottleneck: `correctness-risk`, `python-overhead`
- Repositories: 1

Also known as: Problems/algorithms declare a thread-safety level; Python objects are none → process islands auto-selected instead of thread islands

## Cases

### [esa/pygmo2](../../analyses/esa__pygmo2.md)

- Evidence: [pygmo/problem.cpp · prob_inner<py::object>::get_thread_safety (returns thread_safety::none)](https://github.com/esa/pygmo2/blob/dd86770687ced2f53278516909532ae5755bfec6/pygmo/problem.cpp), [pygmo/island.cpp · gil_thread_ensurer](https://github.com/esa/pygmo2/blob/dd86770687ced2f53278516909532ae5755bfec6/pygmo/island.cpp)
- Use in training: Auto-pick the executor: threads if env/reward functions are pure C++/GPU, processes if Python.
- Pitfalls: Because of the GIL, Python fitness gets no gain from thread parallelism.

