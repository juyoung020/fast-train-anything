# kfxw/DiffGeo — latent diffusion airfoil generation (relevance: partial)

## Overview
The code released with an AIAA J. 2026 paper. An autodecoder puts UIUC airfoils into a low-dimensional latent space, and an x0-prediction diffusion model (β linear 1e-4~2e-2, 1000 steps) is trained in that space. Area and maximum-thickness targets are met by gradient guidance at sampling time. An agent skill (`skills/diffgeo-airfoil-generation`) is included. No speed numbers.

## Techniques
1. **Latent-space design search**: the autodecoder loss has three terms: reconstruction error, latent L2 and shape smoothness. The dimension of design variables shrinks and fewer unrealizable shapes appear.
2. **Gradient guidance** (`diffusion.py::sample_loop`): at every step of the reverse process, x0 is predicted, the energy is computed, and x is corrected by β_t·scale with `autograd.grad`. There is no need to retrain per condition. The cost is one more forward and backward pass per step (estimated).
3. **Device-resident data**: the whole latent dataset stays as a GPU tensor and is indexed with `torch.randint`. No DataLoader.

## Anti-patterns
- The training loop synchronizes with `float(loss.detach().cpu())` every step (for progress display).

## Use in training
- Replace the action space of shape or parameter design RL with the learned latent space.
- For conditional generation, use differentiable constraint guidance instead of retraining.

## Sources
- https://github.com/kfxw/DiffGeo/blob/0da3def480a64ef67d1676fe04f19ab08f9b7153/src/diffgeo/diffusion.py
- https://github.com/kfxw/DiffGeo/blob/0da3def480a64ef67d1676fe04f19ab08f9b7153/src/diffgeo/train_diffusion.py
- https://github.com/kfxw/DiffGeo/blob/0da3def480a64ef67d1676fe04f19ab08f9b7153/src/diffgeo/train_autodecoder.py
