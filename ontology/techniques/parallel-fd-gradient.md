# Split finite-difference/complex-step gradients across MPI round-robin over design variables (`parallel-fd-gradient`)

- Category: `differentiation`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Partition finite-difference and complex-step gradients over MPI round-robin by design variable

## Cases

### [mdolab/pyoptsparse](../../analyses/mdolab__pyoptsparse.md)

- Evidence: [pyoptsparse/pyOpt_gradient.py · Gradient.__init__ (mydvs = range(rank, ndvs, size)) / __call__ (comm.Reduce MPI.SUM)](https://github.com/mdolab/pyoptsparse/blob/bf14b60153468391c560cabf777c4097745aa7c0/pyoptsparse/pyOpt_gradient.py)
- Use in training: For non-differentiable black-box sim gradients, split per-variable evaluations across processes, and for complex-capable code use complex step to avoid differencing error.
- Pitfalls: Relative step (fdr/cdr) is max(|h·x|, h) - a fixed step is meaningless if variable scaling is bad (code comment)
- Pitfalls: The failure flag is LOR-allreduced so one failure fails everything

```
self.mydvs = list(range(self.comm.rank, ndvs, self.comm.size))
...
gobj[i] = np.imag(fobj_ph) / np.imag(sensStep)   # complex step
self.comm.Reduce(gobj.copy(), gobj, op=MPI.SUM, root=0)
```

