# When switching expression modes, auto-wrap forward in torch.compile(mode="reduce-overhead") if CUDA is available (`auto-compile-reduce-overhead`)

- Category: `jit-compilation`
- Bottleneck: `launch-overhead`, `python-overhead`
- Repositories: 1

Also known as: On switching to expression mode, forward is automatically wrapped in torch.compile(mode="reduce-overhead") when CUDA is available; keeps original forward on failure

## Cases

### [astroautomata/SymTorch](../../analyses/astroautomata__SymTorch.md)

- Evidence: [src/symtorch/SymbolicModel.py · switch_to_symbolic (self.forward = torch.compile(self.forward, mode="reduce-overhead", fullgraph=False))](https://github.com/astroautomata/SymTorch/blob/c0a7477cdfb01056fa8833bdf2b04c4ecf7ab1c8/src/symtorch/SymbolicModel.py)
- Use in training: For expression forwards made of chains of small elementwise ops, remove launch cost via compilation and CUDA graphs.
- Pitfalls: Only enabled with CUDA and no option to disable it (code TODO). CPU vs GPU performance comparisons measure different paths.
- Pitfalls: reduce-overhead uses CUDA graphs, so changing input shapes triggers recapture.

