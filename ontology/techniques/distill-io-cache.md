# Re-calling distill with the same input and parameters reuses saved I/O numpy arrays, skipping block re-execution (`distill-io-cache`)

- Category: `preprocessing-reduction`
- Bottleneck: `pcie-transfer`, `preprocessing-cost`
- Repositories: 1

Also known as: Calling distill again with the same inputs and parameters reuses stored input/output numpy arrays, skipping block re-execution

## Cases

### [astroautomata/SymTorch](../../analyses/astroautomata__SymTorch.md)

- Evidence: [src/symtorch/SymbolicModel.py · SymbolicModel._check_cache_hit / distill_data](https://github.com/astroautomata/SymTorch/blob/c0a7477cdfb01056fa8833bdf2b04c4ecf7ab1c8/src/symtorch/SymbolicModel.py)
- Use in training: In repeated evaluation/distillation, compute teacher outputs on the same data once and cache them.
- Pitfalls: The cache check itself moves the full input via cpu().numpy() to compare.

