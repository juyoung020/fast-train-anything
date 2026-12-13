# Orthogonalize momentum of 2D weights with Newton-Schulz/Polar Express polynomial iterations (Muon->ANVIL) (`newton-schulz-orthogonalized-update`)

- Category: `optimizer-design`
- Bottleneck: `compute-bound`, `iteration-count`, `launch-overhead`, `sample-efficiency`
- Repositories: 6

Also known as: Collection of optax-based optimizers such as Muon/MuonH/Scion/SOAP/Kron/Sophia / Fuse the degree-5 Newton-Schulz orthogonalization with torch.compile / Muon (3 NS steps) + weight-norm renormalization on conv filters, fused SGD for the rest / Muon with NS quintic; transposes when rows>cols to compute the small Gram (XXᵀ), AOL/Schatten preconditioning only on first iteration via lax.cond / Orthogonalize momentum updates with quintic Newton-Schulz iteration (bf16, no SVD) / Update 2D weights by orthogonalizing momentum with Newton-Schulz/Polar Express polynomial iteration (Muon→ANVIL); same-shape matrices grouped into banks for batched processing

## Cases

### [KellerJordan/Muon](../../analyses/KellerJordan__Muon.md)

- Evidence: [muon.py · zeropower_via_newtonschulz5](https://github.com/KellerJordan/Muon/blob/f98f1cacc0263b04290753e32be8d498c1efc806/muon.py)
- Effect: claim: GPT-2 small speedrun 1.35x, CIFAR-10 94% 3.3→2.6 A100-seconds; source: README.md; conditions: within modded-nanogpt/airbench recipes
- Use in training: Apply to transformer/CNN hidden weight updates to reach the same loss in fewer steps. 3 matmuls × 5 iterations only adds GEMM cost and runs on bf16 tensor cores.
- Pitfalls: coefficients maximize the slope near zero to finish in 5 iterations — singular values do not converge to 1 but land in about 0.5-1.5 (US'V^T). Unsuitable where an exact polar decomposition is needed
- Pitfalls: transpose to the wide side so X@X^T is the small square (.mT if rows>cols). Missing the transpose raises matmul cost
- Pitfalls: dividing by the Frobenius norm guarantees spectral norm ≤1 — without this normalization bf16 iteration diverges

```
a, b, c = (3.4445, -4.7750,  2.0315)
X = G.bfloat16()
if G.size(-2) > G.size(-1): X = X.mT
X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
for _ in range(steps):
    A = X @ X.mT
    B = b * A + c * A @ A
    X = a * X + B @ X
```

### [KellerJordan/cifar10-airbench](../../analyses/KellerJordan__cifar10-airbench.md)

- Evidence: [airbench94_muon.py · Muon.step](https://github.com/KellerJordan/cifar10-airbench/blob/4c1b6d1e3889b037efadcfd5c0ea65b246592362/airbench94_muon.py)
- Effect: claim: 94% 3.09s (compiled version) → 2.59s; source: README.md; conditions: A100
- Use in training: Muon only on conv filters even for small CNN policy nets.
- Pitfalls: NS steps=3 here — small models and short training can use even fewer iterations

```
p.data.mul_(len(p.data)**0.5 / p.data.norm()) # normalize the weight
update = zeropower_via_newtonschulz5(g.reshape(len(g), -1)).view(g.shape)
```

### [KellerJordan/modded-nanogpt](../../analyses/KellerJordan__modded-nanogpt.md)

- Evidence: [track_1_short/optim/anvil.py · ANVIL_MAPS / anvil_cascade / AnvilAndAdam](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/track_1_short/optim/anvil.py)
- Effect: claim: core of the 45 min → 40 s path with Muon etc. (10B → 330M tokens); source: README.md; conditions: combined effect with other techniques
- Use in training: Sample-efficient optimizer also applicable to hidden matrices of RL policy/value nets. bmm-batch same shapes.
- Pitfalls: embeddings, lm_head and scalars use Adam separately (only matrix params orthogonalized).
- Pitfalls: coefficients re-derived per run — hard to transfer as-is to other model sizes.

```
# Six quintic spectral maps applied to the velocity Gram, re-derived for this run
ANVIL_MAPS = [
    (3.923798038567, -6.095026865488, 3.905234618423),
    (3.278126713798, -3.328923386476, 0.989127286973), ... ]
```

### [MoonshotAI/Moonlight](../../analyses/MoonshotAI__Moonlight.md)

- Evidence: [examples/toy_train.py · zeropower_via_newtonschulz5](https://github.com/MoonshotAI/Moonlight/blob/c2ad5b20c605086526a179d36901bfc41b52b44b/examples/toy_train.py)
- Use in training: Fuse elementwise ops (scale, add) between matmuls to reduce kernel count.
- Pitfalls: A function decorated with @torch.compile recompiles per shape - compile time grows with many distinct matrix shapes

### [google-deepmind/optax](../../analyses/google-deepmind__optax.md)

- Evidence: [optax/contrib/_muon.py · _base_newton_schulz_iteration](https://github.com/google-deepmind/optax/blob/c285edbf5f66c6a99758dda3e8a75513b6dd1cc5/optax/contrib/_muon.py), [optax/contrib/_muon.py · _aol_ns_iterator](https://github.com/google-deepmind/optax/blob/c285edbf5f66c6a99758dda3e8a75513b6dd1cc5/optax/contrib/_muon.py), [optax/contrib/_muon.py · orthogonalize_via_newton_schulz](https://github.com/google-deepmind/optax/blob/c285edbf5f66c6a99758dda3e8a75513b6dd1cc5/optax/contrib/_muon.py)
- Use in training: Attach Muon as a single chain in JAX training.
- Pitfalls: transpose the long side using f(X)=f(Xᵀ)ᵀ; compute only the short-side Gram
- Pitfalls: MuonDimensionNumbers rearranges conv/attention tensors into (batch, reduction, output) axes before orthogonalization

```
a = x @ x.T.conj()
b = coeffs[1] * a + coeffs[2] * a @ a
return coeffs[0] * x + b @ x
```

### [marin-community/levanter](../../analyses/marin-community__levanter.md)

- Evidence: [src/levanter/optim/muon.py · muon transform](https://github.com/marin-community/levanter/blob/982cef7f1d8d1a642b825fcd30ab1b44a912f478/src/levanter/optim/muon.py)
- Use in training: Optimizer comparison experiments in JAX training.

