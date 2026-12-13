# Compute only r modes with parallel randomized SVD using oversampling + q power iterations (`randomized-svd-subspace-iteration`)

- Category: `linear-algebra`
- Bottleneck: `algorithmic-complexity`, `memory-capacity`
- Repositories: 5

Also known as: A low-rank basis by randomized range finding (power-iteration option) / Compute only r modes via parallel randomized SVD with oversampling + q power iterations / Halko randomized SVD + subspace iteration / correlation-matrix (snapshot method) POD / Low-rank basis via randomized SVD (Halko) / Randomized QB decomposition (RQB) + power iteration / randomized compressed DMD

## Cases

### [ArnauMiro/pyLowOrder](../../analyses/ArnauMiro__pyLowOrder.md)

- Evidence: [pyLOM/vmmath/src/svd.c · drandomized_svd (r, q, seed)](https://github.com/ArnauMiro/pyLowOrder/blob/613ffcfb78cf0661c4c8d73ae6b0d643d658a09c/pyLOM/vmmath/src/svd.c), [pyLOM/POD/wrapper.py · run(method='randomized', r, q=3, seed)](https://github.com/ArnauMiro/pyLowOrder/blob/613ffcfb78cf0661c4c8d73ae6b0d643d658a09c/pyLOM/POD/wrapper.py)
- Use in training: When only the top r modes are needed for observation/latent dimensionality reduction, use a randomized sketch instead of full SVD to cut cost
- Pitfalls: seed=-1 gives different results per run (fix it for reproducibility)

### [PyDMD/PyDMD](../../analyses/PyDMD__PyDMD.md)

- Evidence: [pydmd/utils.py · compute_rqb(power_iters, oversampling)](https://github.com/PyDMD/PyDMD/blob/024464ff667e4b0226f9ecbe933bc67f3fe21e81/pydmd/utils.py), [pydmd/rdmd.py · RDMD](https://github.com/PyDMD/PyDMD/blob/024464ff667e4b0226f9ecbe933bc67f3fe21e81/pydmd/rdmd.py), [pydmd/cdmd.py · CDMD(compression_matrix='uniform'|'sparse'|'normal'|'sample')](https://github.com/PyDMD/PyDMD/blob/024464ff667e4b0226f9ecbe933bc67f3fe21e81/pydmd/cdmd.py)
- Use in training: For high-dimensional state (video, flow field) time series, extract low-order dynamics with randomized compression + DMD and use them as a prior model for model-based RL.
- Pitfalls: Compressed DMD builds the operator from the compressed X and recovers modes from the uncompressed Y (compute_operator(compressedX, compressedY, nonCompressedY))

### [dynamicslab/pysensors](../../analyses/dynamicslab__pysensors.md)

- Evidence: [pysensors/basis/_svd.py · SVD(TruncatedSVD, algorithm="randomized")](https://github.com/dynamicslab/pysensors/blob/65400cd12e2f2b79e8a24d16852dd1371c14aa4e/pysensors/basis/_svd.py)
- Use in training: Get a POD basis from large snapshot matrices (sim state logs) without a full SVD, for reduced observations/reduced models.
- Pitfalls: Randomized, so without a fixed seed basis and sensor results may vary per run

### [mathLab/EZyRB](../../analyses/mathLab__EZyRB.md)

- Evidence: [ezyrb/reduction/pod.py · POD._rsvd, POD._corrm](https://github.com/mathLab/EZyRB/blob/ae5381300edf7ee85d88982d0ea8d8bb885f7d83/ezyrb/reduction/pod.py)
- Use in training: If the snapshot count << degrees of freedom, eigendecompose the correlation matrix (n_snap x n_snap), and if both are large use randomized SVD.
- Pitfalls: The save_memory=True correlation matrix is a double Python loop and very slow - trades memory for time

```
Omega = np.random.rand(X.shape[1], omega_rank)
Y = np.dot(X, Omega); Q = np.linalg.qr(Y)[0]
for _ in range(self.subspace_iteration): ...
B = np.dot(Q.T.conj(), X)
```

### [pymor/pymor](../../analyses/pymor__pymor.md)

- Evidence: [src/pymor/algorithms/rand_la.py · RandomizedRangeFinder](https://github.com/pymor/pymor/blob/f2318bdb0a050ff69b9283ff6daa5d98949887aa/src/pymor/algorithms/rand_la.py)
- Use in training: Approximate the basis of a large snapshot matrix at O(mnk) to cut the preprocessing cost of ROM and policy compression.
- Pitfalls: If singular values decay slowly power_iterations is needed (requires an adjoint operator)

