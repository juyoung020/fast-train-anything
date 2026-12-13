# Benchmark reproducing the same scene as past releases by switching options per commit timestamp (`commit-pinned-bench-options`)

- Category: `measurement`
- Bottleneck: `measurement-error`
- Repositories: 1

Also known as: Bench that switches options by commit timestamp to reproduce the same scene as past releases

## Cases

### [Genesis-Embodied-AI/Genesis](../../analyses/Genesis-Embodied-AI__Genesis.md)

- Evidence: [tests/benchmarks/test_rigid.py · get_file_morph_options](https://github.com/Genesis-Embodied-AI/Genesis/blob/3b9ed9e6de41490a876c88776989b355aa645c10/tests/benchmarks/test_rigid.py)
- Use in training: Keep performance trend graphs comparing the same work even when defaults change

