# Reverse-mode differentiate GPU kernels themselves with Enzyme autodiff_deferred (kernel-level AD) (`gpu-kernel-ad-enzyme`)

- Category: `differentiation`
- Bottleneck: `developer-time`, `memory-capacity`
- Repositories: 1

Also known as: Reverse-mode differentiate the GPU kernel itself with Enzyme autodiff_deferred (kernel-level AD)

## Cases

### [omlins/ParallelStencil.jl](../../analyses/omlins__ParallelStencil.jl.md)

- Evidence: [src/AD.jl · autodiff_deferred! / autodiff_deferred_thunk!](https://github.com/omlins/ParallelStencil.jl/blob/d465585bf8ba687a5125447f28c50368a5627a2f/src/AD.jl)
- Use in training: Generate the backprop of differentiable GPU sim kernels by kernel-level AD instead of a hand-written adjoint.
- Pitfalls: Specifying the return activity (3rd argument) causes a GPU compile error - the wrapper inserts it automatically.

```
@parallel configcall=f!(A, B, a) AD.autodiff_deferred!(Enzyme.Reverse, f!, Duplicated(A, Ā), DuplicatedNoNeed(B, B̄), a)
```

