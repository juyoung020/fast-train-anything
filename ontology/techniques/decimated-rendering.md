# Render at a lower rate than physics (`decimated-rendering`)

- Category: `training-loop`
- Bottleneck: `pcie-transfer`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Render only at a lower rate than physics

## Cases

### [tayalmanan28/MuJoCo-Tutorial](../../analyses/tayalmanan28__MuJoCo-Tutorial.md)

- Evidence: [tutorial/07_mjx.ipynb · if i % 5 == 0: mjx.get_data_into(...)](https://github.com/tayalmanan28/MuJoCo-Tutorial/blob/7cb080d2e68194576275880c825a4cea79b426e7/tutorial/07_mjx.ipynb), [tutorial/10_troubleshooting.ipynb · Don't render every step — render at 30-60 fps only](https://github.com/tayalmanan28/MuJoCo-Tutorial/blob/7cb080d2e68194576275880c825a4cea79b426e7/tutorial/10_troubleshooting.ipynb)
- Use in training: Do visualization and GPU->CPU transfer during training only every N steps

