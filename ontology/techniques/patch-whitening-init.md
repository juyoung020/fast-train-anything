# Initialize the first conv from the eigendecomposition of training-patch covariance (±eigvec/√λ) and freeze it (`patch-whitening-init`)

- Category: `problem-structure`
- Bottleneck: `sample-efficiency`
- Repositories: 1

Also known as: Initialize the first conv from the eigendecomposition of training image patch covariance (±eigvec/√λ) and freeze the weights

## Cases

### [KellerJordan/cifar10-airbench](../../analyses/KellerJordan__cifar10-airbench.md)

- Evidence: [airbench94_muon.py · CifarNet.init_whiten](https://github.com/KellerJordan/cifar10-airbench/blob/4c1b6d1e3889b037efadcfd5c0ea65b246592362/airbench94_muon.py)
- Use in training: Compute input statistics directly from data and skip first-layer training — observation normalization/whitening by analysis instead of learning.
- Pitfalls: only the bias trains for the first 3 epochs then freezes — via a detach argument instead of toggling requires_grad (avoids recompile)

```
patches = train_images.unfold(2,h,1).unfold(3,w,1).transpose(1,3).reshape(-1,c,h,w).float()
est_patch_covariance = (patches_flat.T @ patches_flat) / len(patches_flat)
eigenvalues, eigenvectors = torch.linalg.eigh(est_patch_covariance, UPLO="U")
self.whiten.weight.data[:] = torch.cat((eigenvectors_scaled, -eigenvectors_scaled))
```

