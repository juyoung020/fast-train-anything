# Precompile 2000+ species ASCII thermo/transport property inputs (thermo.inp) into a binary database (`precompiled-binary-thermo-db`)

- Category: `preprocessing-reduction`
- Bottleneck: `preprocessing-cost`, `serialization`
- Repositories: 1

Also known as: Precompile the 2000+ species ASCII thermodynamic and transport property inputs (thermo.inp, trans.inp) into unformatted binary DBs (thermo.lib, trans.lib) at build time

## Cases

### [nasa/cea](../../analyses/nasa__cea.md)

- Evidence: [source/database_compile.f90 · compile_thermo_database](https://github.com/nasa/cea/blob/62ecfcc64ce9b87461417c42b0aef437a77864eb/source/database_compile.f90), [source/database_compile.f90 · compile_transport_database](https://github.com/nasa/cea/blob/62ecfcc64ce9b87461417c42b0aef437a77864eb/source/database_compile.f90)
- Use in training: Remove the repeated text-parsing preprocessing cost from simulator initialization that uses large property and species tables.
- Pitfalls: Fortran unformatted binary files are poorly portable across compilers and endianness, so they must be generated to match the target environment when building distribution wheels and platform builds

```
open(newunit=iothm, file='thermo.lib', status='replace', action='write', form='unformatted')
call utherm(ioinp, ioout, iosch, iothm, ok)
```

