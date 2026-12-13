# JIT-build per-device C++/CUDA extensions on first use via torch.utils.cpp_extension.load and write a torch version file in the build directory… (`jit-extension-version-cache`)

- Category: `jit-compilation`
- Bottleneck: `developer-time`, `recompilation`
- Repositories: 1

Also known as: JIT-build per-device C++/CUDA extensions on first use via torch.utils.cpp_extension.load, leaving a torch version file in the build dir to rebuild only on version change

## Cases

### [huggingface/optimum-quanto](../../analyses/huggingface__optimum-quanto.md)

- Evidence: [optimum/quanto/library/extensions/extension.py · Extension.lib](https://github.com/huggingface/optimum-quanto/blob/d0b252b64a93df68594cf8674818df509737c77b/optimum/quanto/library/extensions/extension.py)
- Use in training: Custom kernels in training code avoid recompiling every run via a version-keyed disk cache
- Pitfalls: Keyed only on torch version, so a stale build may be used if the CUDA toolkit or GPU arch changes (estimated)

```
if pytorch_build_version != torch.__version__:
    shutil.rmtree(self.build_directory)
self._lib = load(..., build_directory=self.build_directory, ...)
```

