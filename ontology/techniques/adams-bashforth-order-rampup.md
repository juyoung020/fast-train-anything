# Fixed-step Adams-Bashforth ramps order up from first order (Euler) with accumulated history; one function evaluation per step (`adams-bashforth-order-rampup`)

- Category: `integrator-solver`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Fixed-step Adams-Bashforth raises order from 1st (Euler) as history accumulates - 1 function evaluation per step

## Cases

### [DLR-AE/LoadsKernel](../../analyses/DLR-AE__LoadsKernel.md)

- Evidence: [loadskernel/integrate.py · AdamsBashforth.time_step](https://github.com/DLR-AE/LoadsKernel/blob/f7d90f147bce2492683b00fdadc3c007f15f09bd/loadskernel/integrate.py)
- Use in training: For sims with expensive right-hand sides (aero tables, neural surrogates), AB (1 eval) instead of RK4 (4 evals) cuts step cost.
- Pitfalls: Multistep methods must clear history and restart from 1st order after resets/discontinuities (contacts)
- Pitfalls: Estimate: stability region narrower than RK4

```
# Je nach dem wie viele zurückliegende Schritte verfügbar sind, wird die Ordnung des Verfahrens erhöht.
if self.i == 1:
    y1 = y0 + h * self.dy[-1]
elif self.i == 2:
    y1 = y0 + h * (3.0 / 2.0 * self.dy[-1] - 1.0 / 2.0 * self.dy[-2])
```

