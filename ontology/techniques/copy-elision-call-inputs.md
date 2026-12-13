# Elide copy nodes that only assemble CALL inputs; pass original argument pointer + offset (codegen) (`copy-elision-call-inputs`)

- Category: `memory-layout`
- Bottleneck: `memory-roundtrip`
- Repositories: 1

Also known as: Elide copy nodes that only assemble CALL inputs and pass original argument pointers + offsets directly (codegen)

## Cases

### [casadi/casadi](../../analyses/casadi__casadi.md)

- Evidence: [casadi/core/sx_function.cpp · SXFunction::init_copy_elision (copy_elision_arg, copy_elision_offset)](https://github.com/casadi/casadi/blob/5bc2c4b99eb5253c74c45b10a0943359143ab867/casadi/core/sx_function.cpp)
- Use in training: Eliminate unnecessary buffer copies at sub-function call boundaries.
- Pitfalls: Disabled if GlobalOptions::copy_elision_min_size==-1

