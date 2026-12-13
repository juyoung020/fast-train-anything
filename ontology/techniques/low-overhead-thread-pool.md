# Lightweight threads bypassing the task scheduler (Polyester @batch) + serial with one thread (`low-overhead-thread-pool`)

- Category: `cpu-parallel`
- Bottleneck: `launch-overhead`
- Repositories: 1

Also known as: Lightweight threads that bypass the task scheduler (Polyester @batch) + serial if 1 thread

## Cases

### [trixi-framework/Trixi.jl](../../analyses/trixi-framework__Trixi.jl.md)

- Evidence: [src/auxiliary/auxiliary.jl · macro threaded](https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/src/auxiliary/auxiliary.jl)
- Use in training: For CPU environment parallelism, use a fixed thread pool (batch) + a 1-thread serial branch instead of the default scheduler that creates tasks every step
- Pitfalls: Mixing PtrArray wrapping with Threads.@threads causes a Heisenbug where part of the RHS randomly takes exactly 5 seconds (dg.jl wrap_array comment)

```
expr = @static if _PREFERENCE_THREADING === :polyester
    quote $Trixi.@batch $(expr) end
elseif ... :static
    if $Threads.nthreads() == 1  $(expr)
    else $Threads.@threads :static $(expr) end
```

