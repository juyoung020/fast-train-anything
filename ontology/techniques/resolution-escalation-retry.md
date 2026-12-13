# On solver convergence failure retry with panel count 100→150→200 (`resolution-escalation-retry`)

- Category: `convergence-control`
- Bottleneck: `correctness-risk`, `wallclock-eval-cost`
- Repositories: 1

Also known as: On solver convergence failure, retry raising the panel count 100 -> 150 -> 200

## Cases

### [UCBCFD/AirDbM](../../analyses/UCBCFD__AirDbM.md)

- Evidence: [airfoilEval/airfoil_func_calls.m · panel_default = 100 / panel_step = 50 / while ((error_flag < 0) && (panel_level < 3) ...)](https://github.com/UCBCFD/AirDbM/blob/8679960a76afed84999812170e445069f3a2b09f/airfoilEval/airfoil_func_calls.m)
- Use in training: Use a cheap resolution by default and re-evaluate only failed samples at higher resolution
- Pitfalls: The loop condition is error_flag < 0, so on success (0) only panel_level rises and at 3 it may be overwritten by error_flag 77 (inferred: risk that it runs all three times even on success and is treated as failure - an interpretation reading the code as is)

