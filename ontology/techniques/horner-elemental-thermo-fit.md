# Write 9-coefficient NASA thermo polynomials and derivatives as Fortran elemental Horner form taking a shared logT, removing pow calls and enabling vectorization (`horner-elemental-thermo-fit`)

- Category: `vectorization`
- Bottleneck: `instruction-throughput`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Write the 9-coefficient NASA thermodynamic polynomials and their derivatives as Fortran elemental Horner forms taking a shared logT argument, eliminating power calls and inducing vectorization

## Cases

### [nasa/cea](../../analyses/nasa__cea.md)

- Evidence: [source/fits.f90 · calc_cp](https://github.com/nasa/cea/blob/62ecfcc64ce9b87461417c42b0aef437a77864eb/source/fits.f90), [source/fits.f90 · calc_enthalpy](https://github.com/nasa/cea/blob/62ecfcc64ce9b87461417c42b0aef437a77864eb/source/fits.f90), [source/fits.f90 · calc_gibbs_energy](https://github.com/nasa/cea/blob/62ecfcc64ce9b87461417c42b0aef437a77864eb/source/fits.f90)
- Use in training: In high-frequency evaluation of property and equation-of-state polynomials, replace pow() calls with FMA-friendly Horner multiply-add chains to raise CPU/GPU throughput.
- Pitfalls: If the caller (mixture_calc_thermo) duplicates the interval search and log(T) per property, part of the benefit of the elemental Horner is offset

```
elemental function calc_enthalpy(self, T, logT) result(h)
    h = self%a7/5.0d0
    h = T*h + self%a6/4.0d0
    ...
    h = h/T + self%a2*logT
```

