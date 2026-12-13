# Right-preconditioned GMRES Arnoldi via lax.fori_loop and restarts via lax.while_loop: no host round trips (`device-loop-krylov`)

- Category: `launch-sync`
- Bottleneck: `host-sync`
- Repositories: 1

Also known as: Right-preconditioned GMRES with Arnoldi in lax.fori_loop and restarts in lax.while_loop — no host round trips

## Cases

### [giovannicatalani/jax-rans](../../analyses/giovannicatalani__jax-rans.md)

- Evidence: [src/jaxrans/solvers/krylov.py · gmres_right (lax.fori_loop(0, restart, arnoldi, ...), lax.while_loop(unconverged, ...))](https://github.com/giovannicatalani/jax-rans/blob/f3e67e8042f6993f1f1fccf4c7dc5b788c7f97c9/src/jaxrans/solvers/krylov.py)
- Use in training: Put iterative solvers and rollout convergence loops inside jit as device while_loops to remove per-iteration sync.
- Pitfalls: Right preconditioning minimizes the true residual |b−Ax| (no illusion of a preconditioned residual as with left preconditioning).

