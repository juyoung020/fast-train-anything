# Choose finite-difference sensitivity step size by scanning a ladder and save the evidence file (`fd-step-size-ladder`)

- Category: `verification`
- Bottleneck: `correctness-risk`, `numerical-drift`
- Repositories: 1

Also known as: Scan finite-difference sensitivity step sizes along a ladder, pick one and save the rationale file

## Cases

### [GH-X-ST/Nausicaa](../../analyses/GH-X-ST__Nausicaa.md)

- Evidence: [02_Glider_Design/F_analysis/solve_step_size.py · step-size ladder → C_results/step_size_table.csv](https://github.com/GH-X-ST/Nausicaa/blob/78e75e8d1c710569ac5aff081053e34d57f5d45a/02_Glider_Design/F_analysis/solve_step_size.py)
- Use in training: For finite-difference gradients (system ID, design sensitivity), scan h and pick the flat region between truncation and rounding error.

