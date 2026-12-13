# Solve periodic steady response by harmonic balance (Fourier coefficients) instead of time marching (`harmonic-balance-periodic`)

- Category: `algo-selection`
- Bottleneck: `iteration-count`
- Repositories: 1

Also known as: Solve the periodic steady response by harmonic balance (Fourier coefficients) instead of time marching

## Cases

### [samayala22/tinyvlm](../../analyses/samayala22__tinyvlm.md)

- Evidence: [lib/libhbvlm.cpp · build_scaled_fourier_series / HB solver (uharmonics = 2*harmonics+1)](https://github.com/samayala22/tinyvlm/blob/6e731a0b8dc1620a0bd0f97d191a397a28b063fc/lib/libhbvlm.cpp), [scripts/harmonic_balance.py · harmonic_balance](https://github.com/samayala22/tinyvlm/blob/6e731a0b8dc1620a0bd0f97d191a397a28b063fc/scripts/harmonic_balance.py)
- Use in training: If only the periodic-load (flutter, rotor) steady state is needed, use a simultaneous system of a few harmonics instead of long time integration.
- Pitfalls: Cannot capture transient response, and with too few harmonics the nonlinear response is distorted

