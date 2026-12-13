# Smooth max/min/abs with hardness-controlled softmax-like functions (`smooth-surrogate-functions`)

- Category: `problem-structure`
- Bottleneck: `ill-conditioning`, `iteration-count`
- Repositories: 1

Also known as: Smooth max/min/abs with a hardness-tunable softmax family

## Cases

### [peterdsharpe/AeroSandbox](../../analyses/peterdsharpe__AeroSandbox.md)

- Evidence: [aerosandbox/numpy/surrogate_model_tools.py · softmax(hardness|softness) / softmin](https://github.com/peterdsharpe/AeroSandbox/blob/edad83dd8bb6108dbb1b54aa76a6b34695844613/aerosandbox/numpy/surrogate_model_tools.py), [aerosandbox/aerodynamics/aero_3D/aero_buildup_submodels/softmax_scalefree.py · softmax_scalefree](https://github.com/peterdsharpe/AeroSandbox/blob/edad83dd8bb6108dbb1b54aa76a6b34695844613/aerosandbox/aerodynamics/aero_3D/aero_buildup_submodels/softmax_scalefree.py)
- Use in training: In differentiable sims and rewards, replacing max/clip with smooth approximations stabilizes gradient-based optimization and policy gradients.
- Pitfalls: If hardness is too large it again approaches a derivative discontinuity, and if too small there is model bias

