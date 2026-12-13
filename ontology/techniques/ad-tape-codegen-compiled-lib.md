# Generate C source from a CppAD tape, evaluate as a dynamic library compiled with -Ofast (`ad-tape-codegen-compiled-lib`)

- Category: `codegen`
- Bottleneck: `algorithmic-complexity`, `python-overhead`
- Repositories: 1

Also known as: Generate the CppAD tape as C source and evaluate it as a dynamic library compiled with -Ofast

## Cases

### [stack-of-tasks/pinocchio](../../analyses/stack-of-tasks__pinocchio.md)

- Evidence: [include/pinocchio/src/codegen/cppadcg/algorithm/code-generator-base.hxx · CodeGenBase::compileLib / loadLib / existLib](https://github.com/stack-of-tasks/pinocchio/blob/eed988227087a876e9c4a1af008e0fd5720a1093/include/pinocchio/src/codegen/cppadcg/algorithm/code-generator-base.hxx), [benchmark/timings-cppad-jit.cpp · toBIN / toJIT](https://github.com/stack-of-tasks/pinocchio/blob/eed988227087a876e9c4a1af008e0fd5720a1093/benchmark/timings-cppad-jit.cpp)
- Use in training: Symbolically tracing the dynamics and Jacobians of a fixed robot model once, making them branch-free straight-line C code and caching it makes every-step evaluation faster than generic templated code
- Pitfalls: -Ofast breaks IEEE rules so it may not match the reference implementation bit for bit
- Pitfalls: existLib reuses an already-built library, so cache invalidation must be handled yourself when the model changes (inferred)

```
void compileLib(const std::string & gcc_path = "/usr/bin/gcc",
                const std::string & compile_options = "-Ofast")
{ CppAD::cg::GccCompiler<Scalar> compiler(gcc_path);
  compile_flags[0] = compile_options; ...
  dynamicLibManager_ptr->createDynamicLibrary(compiler, false); }
```

