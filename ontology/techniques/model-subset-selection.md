# Exhaustive search over model subsets to pick the minimum-variance combination (`model-subset-selection`)

- Category: `algo-selection`
- Bottleneck: `sample-efficiency`
- Repositories: 1

Also known as: Choose the minimum-variance combination by exhaustive search over model subsets

## Cases

### [nasa/MXMCPy](../../analyses/nasa__MXMCPy.md)

- Evidence: [mxmc/optimizers/model_selection.py · AutoModelSelection.optimize](https://github.com/nasa/MXMCPy/blob/5b5d0d74106f8701d951d00aa64a8b06d0dc8666/mxmc/optimizers/model_selection.py)
- Use in training: With several approximate sims, choose which combination really reduces variance, including cost.
- Pitfalls: Combinatorial explosion as the model count grows

