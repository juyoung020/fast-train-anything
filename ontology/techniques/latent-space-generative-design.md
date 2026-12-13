# Compress shapes into a low-dim latent (auto-decoder) and run diffusion sampling there to cut design-space search cost (`latent-space-generative-design`)

- Category: `model-reduction`
- Bottleneck: `algorithmic-complexity`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Compress shapes into a low-dim latent (auto-decoder), then run diffusion sampling in that space — cheaper design-space exploration

## Cases

### [kfxw/DiffGeo](../../analyses/kfxw__DiffGeo.md)

- Evidence: [src/diffgeo/train_autodecoder.py · train (recon + latent_l2 + smoothness)](https://github.com/kfxw/DiffGeo/blob/0da3def480a64ef67d1676fe04f19ab08f9b7153/src/diffgeo/train_autodecoder.py), [src/diffgeo/train_diffusion.py · train loop (latent_tensor[choice])](https://github.com/kfxw/DiffGeo/blob/0da3def480a64ef67d1676fe04f19ab08f9b7153/src/diffgeo/train_diffusion.py)
- Use in training: Replace the action space (shape parameters) of design optimization/RL with a learned latent space to cut dimensionality and infeasible shapes.
- Pitfalls: Without latent L2 and shape smoothness regularization the latent space is uneven and diffusion training is hard (both terms are in the loss).

