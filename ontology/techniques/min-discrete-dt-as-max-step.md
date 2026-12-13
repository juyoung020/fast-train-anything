# Use the min dt of discrete subsystems as max_step of the continuous integrator (`min-discrete-dt-as-max-step`)

- Category: `problem-structure`
- Bottleneck: `correctness-risk`
- Repositories: 1

Also known as: Use the minimum dt of discrete subsystems as the continuous integrator's max_step

## Cases

### [simupy/simupy](../../analyses/simupy__simupy.md)

- Evidence: [simupy/block_diagram.py · self.dt = np.min(self.dts[self.dts != 0.0]); integrator_options['max_step'] = self.dt](https://github.com/simupy/simupy/blob/1c2c43af5d2363b8e85628a0681d2598ee00dd00/simupy/block_diagram.py)
- Use in training: When mixing control period and physics integration, so adaptive steps do not skip control updates

