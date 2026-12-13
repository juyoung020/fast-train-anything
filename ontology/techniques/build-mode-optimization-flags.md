# Per-build-mode optimization flags (standard -O1, release -O3, release_native -O3 -march=native) (`build-mode-optimization-flags`)

- Category: `codegen`
- Bottleneck: `developer-time`, `instruction-throughput`
- Repositories: 3

Also known as: Build generated C code as Release (Ninja+clang) instead of Debug / Optimization flags per build mode (standard -O1, release -O3, release_native -O3 -march=native) / Release opt-level 3 + fat LTO + codegen-units 1, dev build optimizes only dependencies at opt 3

## Cases

### [meco-group/CCTA-impact-2026](../../analyses/meco-group__CCTA-impact-2026.md)

- Evidence: [impact_tutorial/design5.py · rockit.GlobalOptions.set_cmake_build_type('Release')](https://github.com/meco-group/CCTA-impact-2026/blob/415bf1aa33a5ad2141e480be68cc8b949379a965/impact_tutorial/design5.py), [impact_tutorial/README.md · Step 3: On the runtime statistics](https://github.com/meco-group/CCTA-impact-2026/blob/415bf1aa33a5ad2141e480be68cc8b949379a965/impact_tutorial/README.md)
- Use in training: When attaching code-generated dynamics and solvers to a training loop, always check the build type is Release.

```
rockit.GlobalOptions.set_cmake_flags(['-G','Ninja','-DCMAKE_C_COMPILER=clang','-DCMAKE_CXX_COMPILER=clang'])
rockit.GlobalOptions.set_cmake_build_type('Release')
```

### [meco-group/impact](../../analyses/meco-group__impact.md)

- Evidence: [impact/mpc.py · MPC.export(mode='standard')](https://github.com/meco-group/impact/blob/f658034303766f73b92fe3517a38b0f7e50bb945/impact/mpc.py)
- Use in training: Build generated-code-based environments and controllers as release_native on the training server and as release for submission and deployment.
- Pitfalls: The default is -O1, so unless specified it is deployed under-optimized
- Pitfalls: -march=native breaks if the deployment target CPU differs

```
if mode == 'standard':   optimization_compilation_flags = ['-O1']
elif mode == 'debug':    optimization_compilation_flags = ['-g']
elif mode == 'release':  optimization_compilation_flags = ['-O3']
elif mode == 'release_native': optimization_compilation_flags = ['-O3', '-march=native']
```

### [wesfly/kestrel](../../analyses/wesfly__kestrel.md)

- Evidence: [Cargo.toml · [profile.release] lto = "fat", codegen-units = 1; [profile.dev.package."*"] opt-level = 3](https://github.com/wesfly/kestrel/blob/86cba907d341b50336ea6e04e205edf29f24d021/Cargo.toml)
- Use in training: Use LTO + a single codegen unit for deployment and training builds of Rust/C++ sim kernels, and optimize only dependencies in the dev loop to keep build speed.
- Pitfalls: fat LTO and codegen-units 1 lengthen build time - use the dynamic_linking feature for development

