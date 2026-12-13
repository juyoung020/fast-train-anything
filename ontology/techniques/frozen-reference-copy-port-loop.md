# Run CPU->GPU porting in plan, refactor, translate, evaluate rounds (`frozen-reference-copy-port-loop`)

- Category: `sim-porting`
- Bottleneck: `correctness-risk`, `developer-time`
- Repositories: 1

Also known as: Run CPU->GPU porting in plan -> refactor -> translate -> evaluate rounds, freezing the original as {fn}_reference, separating accuracy and performance scripts, recording the last working commit, and stopping after 3 failures per stage

## Cases

### [NVIDIA/skills](../../analyses/NVIDIA__skills.md)

- Evidence: [skills/nsight-port-cpu-to-gpu/SKILL.md · {fn}_reference / Stop after 3 attempts per step](https://github.com/NVIDIA/skills/blob/77df7e6e2c3d0183984e589eec71739a415a0f66/skills/nsight-port-cpu-to-gpu/SKILL.md)
- Use in training: When moving a sim function to the GPU, keep a frozen reference version in the same binary and compare against it every round.
- Pitfalls: Without a defined rollback procedure (last_working_commit), you keep stacking on a broken state

