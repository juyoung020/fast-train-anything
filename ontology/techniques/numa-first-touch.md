# In CPU multithreading, the thread that will use an array initializes it first (first-touch) (`numa-first-touch`)

- Category: `cpu-parallel`
- Bottleneck: `memory-bandwidth`
- Repositories: 1

Also known as: On CPU multithreading, the thread that will write the array initializes it first (first-touch)

## Cases

### [mberto79/XCALibre.jl](../../analyses/mberto79__XCALibre.jl.md)

- Evidence: [src/Multithread/firsttouch.jl · first-touch initialization](https://github.com/mberto79/XCALibre.jl/blob/e22f1a32f6fcf8812041c7fd0b5d740a855e6c45/src/Multithread/firsttouch.jl)
- Use in training: On multi-socket CPUs, have worker threads initialize environment buffers themselves to reduce remote memory access.
- Pitfalls: CPU only, small effect on a single socket (inferred)

