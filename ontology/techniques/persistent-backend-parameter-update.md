# On re-solve update only MOI.Parameter values without rebuilding model or solver (persistent backend) (`persistent-backend-parameter-update`)

- Category: `warm-start-continuation`
- Bottleneck: `recompilation`, `wallclock-eval-cost`
- Repositories: 1

Also known as: On re-solve, update only MOI.Parameter values without rebuilding model/solver (persistent backend)

## Cases

### [infiniteopt/InfiniteOpt.jl](../../analyses/infiniteopt__InfiniteOpt.jl.md)

- Evidence: [src/TranscriptionOpt/transcribe.jl · transcribe_parameter_functions! (set = MOI.Parameter(p_value), update_parameter_functions)](https://github.com/infiniteopt/InfiniteOpt.jl/blob/127d68e7384cced3791371d5c44662a9b806eba8/src/TranscriptionOpt/transcribe.jl), [docs/src/tutorials/resolves.md · Re-solve Tutorial (set_parameter_value)](https://github.com/infiniteopt/InfiniteOpt.jl/blob/127d68e7384cced3791371d5c44662a9b806eba8/docs/src/tutorials/resolves.md)
- Use in training: For MPC/trajectory optimization called repeatedly during training, make initial state and goal parameters and build the model once (removes build cost).
- Pitfalls: With update_parameter_functions=false, parameter functions are baked in as constants and cannot change on re-solve (but the model is smaller).

```
val_type = data.update_parameter_functions ? JuMP.VariableRef : Float64
if data.update_parameter_functions
    jump_pref = JuMP.@variable(backend.model, base_name = p_name, set = MOI.Parameter(p_value))
else
    jump_pref = p_value      # if not updating, bake in as a constant to reduce variable count
end
```

