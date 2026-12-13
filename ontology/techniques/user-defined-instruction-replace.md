# Define hardware instructions (SIMD, accelerator) as small semantically equivalent procedures (`user-defined-instruction-replace`)

- Category: `simd-intrinsics`
- Bottleneck: `compute-bound`, `developer-time`
- Repositories: 1

Also known as: Define hardware instructions (SIMD, accelerators) as small semantically equivalent procedures and replace code blocks with calls to them, matching memory kinds (replace_all, mem_aware)

## Cases

### [exo-lang/exo](../../analyses/exo-lang__exo.md)

- Evidence: [src/exo/stdlib/scheduling.py · replace_all / call_site_mem_aware_replace](https://github.com/exo-lang/exo/blob/defe17283d15553ca9d6ad70b2e9f4c22ff36ce2/src/exo/stdlib/scheduling.py)
- Use in training: Use new SIMD extensions/accelerator instructions in kernels without modifying the compiler
- Pitfalls: Target block shape must exactly match the instruction definition

