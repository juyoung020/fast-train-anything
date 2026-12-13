# KellerJordan/Muon

## Overview
The reference implementation of Muon (MomentUm Orthogonalized by Newton-schulz). A single file (muon.py, about 280 lines). After building an SGD-momentum (Nesterov) update, it replaces that update for each 2D hidden weight with the "nearest orthogonal matrix". Orthogonalization runs 5 iterations of a Newton-Schulz quintic polynomial in bf16 instead of SVD, which is cheap on GPU tensor cores. Embeddings, the output head, gains and biases are handled by an internal AdamW (MuonWithAuxAdam).

## Speed claims
| Claim | Condition | Source |
|---|---|---|
| CIFAR-10 94% 3.3 → 2.6 A100-seconds | airbench recipe | README.md |
| GPT-2 small speedrun 1.35x | modded-nanogpt | README.md |
| GPT-2 XL performance for $175 of compute | External tweet | README.md |

## Techniques
### 1. Newton-Schulz quintic orthogonalization (newton-schulz-orthogonalized-update)
- Bottleneck: orthogonalizing with SVD is slow on GPU and needs fp32. NS iteration uses only matmul and runs on bf16 tensor cores.
- Location: `zeropower_via_newtonschulz5`
```python
a, b, c = (3.4445, -4.7750,  2.0315)
X = G.bfloat16()
if G.size(-2) > G.size(-1): X = X.mT          # transpose so the smaller side forms the Gram matrix
X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)   # spectral norm ≤ 1
for _ in range(steps):
    A = X @ X.mT
    B = b * A + c * A @ A                       # quintic polynomial with 3 matmuls
    X = a * X + B @ X
```
- Trick: the coefficients (3.4445, −4.7750, 2.0315) maximize the slope near 0. They give up convergence and instead push singular values toward [0.5, 1.5] in just 5 iterations (docstring). The claim is that model performance is not affected.
- Register/memory view: the transpose that makes X@X^T on the shorter side is itself a FLOP saving. 3 GEMMs per iteration (m×n·n×m, m×m·m×m, m×m·m×n).
- Pitfall: without normalization it diverges in bf16. Do not use it when an exact orthogonal matrix is needed (for example a rotation matrix).
- Use in training: reduces the number of steps compared with Adam in MLP/Transformer policy networks with large hidden layers.

### 2. Hybrid optimizer by parameter group (hybrid-optimizer-param-groups)
- MuonWithAuxAdam branches the rule per group using the `use_muon` flag. Example lr: head 0.22, embedding 0.6, scalars 0.04 (Adam), hidden 0.05 (Muon).
- Pitfall: do not use Muon on the first conv, embeddings and head (README).

### 3. Round-robin distributed computation + all_gather (round-robin-param-compute-allgather)
```python
params = sorted(params, key=lambda x: x.size(), reverse=True)
for base_i in range(len(params))[::ws]:
    if base_i + rank < len(params): ...   # compute NS only for my share of matrices
    dist.all_gather(params_pad[base_i:base_i+ws], params_pad[base_i+rank])
```
- Sorting by descending size makes tensor sizes within a round similar, and empty slots are padded with empty_like.
- grad None → filled with zeros to keep the collective order (remnants of a commented-out `continue`).

### 4. Shape-based update-size correction (update-rms-shape-scaling)
`update *= max(1, rows/cols)**0.5`: a muP-style correction so that lr need not be retuned when width changes. The unit of lr is "spectral norm per update".

## Verification and measurement
No tests. The effect is verified by external speedrun records (modded-nanogpt records, cifar10-airbench).

## Anti-patterns
- Skipping grad None causes a distributed deadlock; it must take part with a zero gradient.

## Sources
- https://github.com/KellerJordan/Muon/blob/f98f1cacc0263b04290753e32be8d498c1efc806/muon.py
- https://github.com/KellerJordan/Muon/blob/f98f1cacc0263b04290753e32be8d498c1efc806/README.md
- https://kellerjordan.github.io/posts/muon/
