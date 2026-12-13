# genfft: fixed-size DFT as an expression DAG with algebraic simplification, hash-based CSE, and recursive DAG partition scheduling into register-friendly straight-line code (`dag-scheduled-codelet-generator`)

- Category: `codegen`
- Bottleneck: `instruction-throughput`, `register-pressure`
- Repositories: 1

Also known as: genfft — build a fixed-size DFT as an expression DAG and generate register-friendly straight-line code via algebraic simplification, hash-based CSE and recursive DAG-partition scheduling

## Cases

### [FFTW/fftw3](../../analyses/FFTW__fftw3.md)

- Evidence: [genfft/algsimp.ml · Algebraic simplifier/elimination of common subexpressions (hashCSE, equalCSE)](https://github.com/FFTW/fftw3/blob/a7b679c528330cf6258253d6dcf5ec90552e6c93/genfft/algsimp.ml), [genfft/schedule.ml · Dag scheduler (recursively partitions the DAG)](https://github.com/FFTW/fftw3/blob/a7b679c528330cf6258253d6dcf5ec90552e6c93/genfft/schedule.ml), [genfft/gen_notw.ml · no-twiddle codelet generation](https://github.com/FFTW/fftw3/blob/a7b679c528330cf6258253d6dcf5ec90552e6c93/genfft/gen_notw.ml)
- Use in training: Prototype for turning fixed-size small transforms (small matrix inverse, rotations, fixed stencils) into straight-line code with a symbolic generator
- Pitfalls: generated code is in release tarballs, not the repo — building straight from GitHub source needs OCaml (per description)

```
(* This file contains the instruction scheduler, which finds an
   efficient ordering for a given list of instructions.
   The scheduler analyzes the DAG (directed acyclic graph) formed by
   the instruction dependencies, and recursively partitions it. *)
```

