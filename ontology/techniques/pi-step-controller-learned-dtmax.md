# PI error control + rejection history learns a stable dt cap (probe and back off) (`pi-step-controller-learned-dtmax`)

- Category: `convergence-control`
- Bottleneck: `iteration-count`, `wallclock-eval-cost`
- Repositories: 1

Also known as: PI error control + rejection history to learn a stable dt ceiling (probe and back off)

## Cases

### [PyFR/PyFR](../../analyses/PyFR__PyFR.md)

- Evidence: [pyfr/integrators/explicit/controllers.py · ExplicitPIController.advance_to](https://github.com/PyFR/PyFR/blob/6c98fd739dbd1e275484343b9a81891952abaa96/pyfr/integrators/explicit/controllers.py), [pyfr/integrators/controllers.py · _update_dtlim](https://github.com/PyFR/PyFR/blob/6c98fd739dbd1e275484343b9a81891952abaa96/pyfr/integrators/controllers.py)
- Use in training: In adaptive-step sims, estimate the stability limit online to reduce repeated rejections
- Pitfalls: Error estimation causes a host sync every step through run_kernels(wait=True) and MPI Allreduce

```
fac = err**-expa * self._errprev**expb
fac = min(maxf, max(minf, saff*fac))
...
if accepted: self._nstable += 1; if self._nstable >= confirm: self._dtlim *= probe
else: self._dtlim = self._dtmax_backoff*dt
```

