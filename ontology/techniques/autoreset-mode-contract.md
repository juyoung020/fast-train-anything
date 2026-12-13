# Explicit autoreset timing contract (NEXT_STEP / SAME_STEP / DISABLED) (`autoreset-mode-contract`)

- Category: `training-loop`
- Bottleneck: `correctness-risk`
- Repositories: 1

## Cases

### [Farama-Foundation/Gymnasium](../../analyses/Farama-Foundation__Gymnasium.md)

- Evidence: [gymnasium/vector/vector_env.py · AutoresetMode](https://github.com/Farama-Foundation/Gymnasium/blob/87e6a07ddda432501f58c50c830cd0c6bb68f19b/gymnasium/vector/vector_env.py)
- Use in training: Check and pin the mode so vector env and training loop share the same autoreset semantics (prevents GAE boundary bugs).
- Pitfalls: NEXT_STEP default: the step call after termination is the reset step, so that transition must be excluded from the buffer - a training loop unaware of the mode learns bogus transitions

