# madder: Kahan-compensated multiply-add (error term e accumulated separately), NEON badder variant (`compensated-state-accumulation`)

- Category: `precision`
- Bottleneck: `numerical-drift`
- Repositories: 2

Also known as: Time-integration state update via TwoSum compensated summation (hi/lo registers) / madder - Kahan compensated multiply-add (error term e accumulated separately), NEON badder variant

## Cases

### [Mozilla-Ocho/llamafile](../../analyses/Mozilla-Ocho__llamafile.md)

- Evidence: [llamafile/tinyblas_cpu.h · madder / badder](https://github.com/Mozilla-Ocho/llamafile/blob/389ca81d4bdd5bfe0f2be86dfae3a05cb7606cff/llamafile/tinyblas_cpu.h)
- Use in training: Error compensation for low-precision accumulation
- Pitfalls: -ffast-math algebraically cancels the compensation term

```
U y = sub(mul(a, b), *e);
U t = add(c, y);
*e = sub(sub(t, c), y);
```

### [PyFR/PyFR](../../analyses/PyFR__PyFR.md)

- Evidence: [pyfr/integrators/kernels/add_with_comp.mako · add_with_comp](https://github.com/PyFR/PyFR/blob/6c98fd739dbd1e275484343b9a81891952abaa96/pyfr/integrators/kernels/add_with_comp.mako), [pyfr/backends/base/makoutil.py · compadd, twosum, fasttwosum](https://github.com/PyFR/PyFR/blob/6c98fd739dbd1e275484343b9a81891952abaa96/pyfr/backends/base/makoutil.py), [pyfr/integrators/explicit/steppers.py · TVDRK3Stepper.step (comp_accum)](https://github.com/PyFR/PyFR/blob/6c98fd739dbd1e275484343b9a81891952abaa96/pyfr/integrators/explicit/steppers.py)
- Use in training: In FP32 GPU sims, reduce position/time accumulation error over long episodes with compensated sums so FP64 is not needed
- Pitfalls: --fmad=true and fast-math break TwoSum, so marking the fp-precise region is mandatory
- Pitfalls: Memory and bandwidth grow by the compensation-term registers

```
def twosum(context, a, b, s, e):
    return (f'{s} = {a} + {b};\n'
            f'{e} = ({a} - ({s} - ({s} - {a}))) + ({b} - ({s} - {a}));')
# Generated code is wrapped in a '#pragma pyfr fp-precise' block to block reassociation optimization
```

