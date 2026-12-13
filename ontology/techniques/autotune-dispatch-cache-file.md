# Save Triton autotune winners to a shared file reused by later runs and all ranks (rank union recorded per checkpoint) (`autotune-dispatch-cache-file`)

- Category: `autotuning`
- Bottleneck: `developer-time`, `recompilation`, `straggler`, `wallclock-eval-cost`
- Repositories: 2

Also known as: Collect measured best kernel/config per GEMM shape (GemmDesc) in a cache, export to file, import on the next run to skip tuning / Save Triton autotune winners to a shared file reused by the next run and all ranks (union of ranks recorded per checkpoint)

## Cases

### [InternLM/lmdeploy](../../analyses/InternLM__lmdeploy.md)

- Evidence: [src/turbomind/kernels/gemm/dispatch_cache.cu · DispatchCache::Export, DispatchCache::Import, ExportDispatchCache](https://github.com/InternLM/lmdeploy/blob/3ce1cb114fb24ba0c591fc8264f6d3e66c50f3f2/src/turbomind/kernels/gemm/dispatch_cache.cu)
- Use in training: Save kernel autotuning results done at each training start to a file to remove restart cost
- Pitfalls: format header and size checks reject caches from other versions (Unsupported dispatch cache format)

```
std::map<GemmDesc, Flat>   cache_;
...
int DispatchCache::Export(std::ostream& os) const
int DispatchCache::Import(std::istream& is)
```

### [axolotl-ai-cloud/axolotl](../../analyses/axolotl-ai-cloud__axolotl.md)

- Evidence: [src/axolotl/integrations/kernels/README.md · Autotune warm-start cache (autotune_cache_path)](https://github.com/axolotl-ai-cloud/axolotl/blob/7ac782c813ce9c17f1e30ed8bf9a4864ebbf1ee7/src/axolotl/integrations/kernels/README.md), [src/axolotl/integrations/kernels/autotune_cache.py · _autotuners](https://github.com/axolotl-ai-cloud/axolotl/blob/7ac782c813ce9c17f1e30ed8bf9a4864ebbf1ee7/src/axolotl/integrations/kernels/autotune_cache.py)
- Use in training: Prevents per-rank autotune timing differences from turning into collective barrier waits in distributed training
- Pitfalls: Records must be ignored if the candidate config matrix changed

```
Under expert parallelism that benchmark lands at different moments on different
ranks, which DeepEP's combine barrier reads as a straggler. autotune_cache_path persists the winners
```

