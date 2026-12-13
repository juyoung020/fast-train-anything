# Auto-select dense/CSR by size (`auto-dense-sparse`)

- Category: `memory-layout`
- Bottleneck: `memory-capacity`
- Repositories: 2

Also known as: CSR mass matrix if nv>60, tile Cholesky (shared memory) for small, 32x32 blocked Cholesky for large Hessians / Mixed dense/sparse block matrix utilities (libsparse); linear UVLM defaults to use_sparse

## Cases

### [ImperialCollegeLondon/sharpy](../../analyses/ImperialCollegeLondon__sharpy.md)

- Evidence: [sharpy/linear/src/libsparse.py · csc_matrix, block_dot, solve](https://github.com/ImperialCollegeLondon/sharpy/blob/3659903672484356ce56d73c727c74b7f629b900/sharpy/linear/src/libsparse.py), [sharpy/linear/src/linuvlm.py · settings_default_dynamic['use_sparse'] = True](https://github.com/ImperialCollegeLondon/sharpy/blob/3659903672484356ce56d73c727c74b7f629b900/sharpy/linear/src/linuvlm.py)
- Use in training: Keep sparse blocks as CSC in state-space assembly to cut memory and multiply cost.
- Pitfalls: C and D are dense anyway (docstring) — sparsity gains are limited to A and B

### [google-deepmind/mujoco_warp](../../analyses/google-deepmind__mujoco_warp.md)

- Evidence: [mujoco_warp/_src/block_cholesky.py · block Cholesky](https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/mujoco_warp/_src/block_cholesky.py), [mujoco_warp/_src/smooth.py · _tile_cholesky_factorize_block](https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/mujoco_warp/_src/smooth.py)
- Effect: claim: Aloha clutter(nv=136, 2048 worlds) 408 MB → 84 MB; source: mujoco_warp/_src/types.py; conditions: seed note
- Use in training: Auto-select dense/sparse by DoF count

