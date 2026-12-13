# Reduce design space dimension to weighted sums of a few baseline shapes chosen by forward search (`compact-basis-design-space`)

- Category: `problem-structure`
- Bottleneck: `iteration-count`, `sample-efficiency`
- Repositories: 1

Also known as: Reduce design-space dimension with a weighted sum of a few baseline shapes chosen by forward search

## Cases

### [UCBCFD/AirDbM](../../analyses/UCBCFD__AirDbM.md)

- Evidence: [pyRunDbM/main.py · dbm_baseline_names_python (12 baseline airfoils) / create_morphed_airfoil](https://github.com/UCBCFD/AirDbM/blob/8679960a76afed84999812170e445069f3a2b09f/pyRunDbM/main.py), [AirOptimizer.m · nvars = 12](https://github.com/UCBCFD/AirDbM/blob/8679960a76afed84999812170e445069f3a2b09f/AirOptimizer.m)
- Effect: Per README, reconstructs over 99% of UIUC with MAE < 0.005 while going from 25 to 12 variables
- Use in training: Reduce policy/shape parameters to weights of a few representative bases to cut search dimension and sample count
- Pitfalls: The baseline-selection (forward search) code is not in this repo - only the resulting name list is hard-coded

```
morphed_airfoil_obj = create_morphed_airfoil(weights, python_baselines, correct_geometry=True)
```

