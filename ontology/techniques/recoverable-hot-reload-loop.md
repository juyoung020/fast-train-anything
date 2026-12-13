# Live-edit loop that swallows errors and skips frames (`recoverable-hot-reload-loop`)

- Category: `training-loop`
- Bottleneck: `developer-time`
- Repositories: 1

Also known as: Live-editing loop that swallows errors and skips frames

## Cases

### [nasa/Mirage.jl](../../analyses/nasa__Mirage.jl.md)

- Evidence: [src/gui.jl · _invoke_frame!](https://github.com/nasa/Mirage.jl/blob/0b812c44eb382e1d0659ccf133d08c7ce3637ae1/src/gui.jl)
- Use in training: A reference for hot-reload structures that fix reward and observation code without restarting in long training and visualization loops
- Pitfalls: invokelatest costs a dynamic dispatch every frame (inferred, small)

```
try
    Base.invokelatest(frame!, app)
catch e
    # log the same error only once, rest 0.1 s and go to the next frame
    sleep(0.1)
end
```

