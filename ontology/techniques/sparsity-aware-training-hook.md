# One-line sparsity_model(model, optimizer, mode) before the training loop for sparse training targeting NPU sparse inference (`sparsity-aware-training-hook`)

- Category: `sparsity`
- Bottleneck: `compute-bound`, `memory-bandwidth`
- Repositories: 1

Also known as: Sparse training for NPU sparse inference with one line sparsity_model(model, optimizer, mode) before the training loop

## Cases

### [airockchip/rknn-toolkit2](../../analyses/airockchip__rknn-toolkit2.md)

- Evidence: [autosparsity/README.md · sparsity_model](https://github.com/airockchip/rknn-toolkit2/blob/2c723177a94fac65cbc036d722907ddbc91980cf/autosparsity/README.md)
- Use in training: If the deployment NPU supports sparse acceleration, learn the sparsity pattern during training
- Pitfalls: Binary wheel (cp38 only); internal sparsity pattern not disclosed

```
from autosparsity.sparsity import sparsity_model
sparsity_model(model, optimizer, mode)
# normal training
```

