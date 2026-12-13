# Direct Poisson solve with FFT/DCT/DST for periodic/Dirichlet/Neumann boundaries (`spectral-poisson-fft`)

- Category: `algo-selection`
- Bottleneck: `algorithmic-complexity`, `iteration-count`
- Repositories: 1

Also known as: Direct Poisson solve via FFT/DCT/DST for periodic/Dirichlet/Neumann boundaries

## Cases

### [arriemeijer-creator/AeroJAX](../../analyses/arriemeijer-creator__AeroJAX.md)

- Evidence: [pressure_solvers/FFT.py · poisson_fft_dirichlet_neumann](https://github.com/arriemeijer-creator/AeroJAX/blob/9e4fa16d5faa7b711ed546be19afad5806562430/pressure_solvers/FFT.py)
- Use in training: For simple-boundary domains, O(N log N) spectral solve instead of iterative solvers.
- Pitfalls: Not exact in regions with obstacles (masks); combined with Brinkman

