# Static args and caching prevent recompilation (`static-args-recompile-guard`)

- Category: `jit-compilation`
- Bottleneck: `python-overhead`, `recompilation`
- Repositories: 10

Also known as: @triton.jit(do_not_specialize=['T']) — no recompilation when sequence length changes; optional features are constexpr via heuristics / A bias-detach argument instead of changing requires_grad; the 96 version keeps two compiled models (training/frozen) and switches via state_dict / Analyze a JAX component's compute source to extract self static attributes automatically and pass them as jit static arguments to control re-tracing / Avoid recompilation via static args and caching / C++ jit cache (8192) + static_argnums, fixed shapes and dtypes / Graph cache keyed by shape, dtype and static-argument values / Put init_cache_length etc. into state as arrays instead of Python ints to avoid recompiling per prompt length / Split shape-determining values into StaticEnvParams (static) and numeric values into EnvParams (traced) / Strip weak_type from user inputs to avoid jit recompilation / Wrap every API function in a tf.function with an explicit input_signature + autograph=False to prevent retracing

## Cases

### [KellerJordan/cifar10-airbench](../../analyses/KellerJordan__cifar10-airbench.md)

- Evidence: [airbench94_muon.py · CifarNet.forward](https://github.com/KellerJordan/cifar10-airbench/blob/4c1b6d1e3889b037efadcfd5c0ea65b246592362/airbench94_muon.py), [airbench96_faster.py · main (model_trainbias / model_freezebias)](https://github.com/KellerJordan/cifar10-airbench/blob/4c1b6d1e3889b037efadcfd5c0ea65b246592362/airbench96_faster.py)
- Use in training: Avoid graph recompilation when freezing some parameters mid-training.

```
x = F.conv2d(x, self.whiten.weight, b if whiten_bias_grad else b.detach())
```

### [MichaelTMatthews/Craftax](../../analyses/MichaelTMatthews__Craftax.md)

- Evidence: [craftax/craftax/envs/craftax_symbolic_env.py · default_static_params / default_params, craftax_step(rng, state, action, params, self.static_env_params)](https://github.com/MichaelTMatthews/Craftax/blob/d8499d3da008f21c8b67404aae72551c9b1d636a/craftax/craftax/envs/craftax_symbolic_env.py)
- Use in training: Keep map size and entity caps static and reward coefficients etc. as traced arguments to avoid vmap and recompilation issues
- Pitfalls: README - first render compile about 30 s, first action about 20 s

```
state, reward = craftax_step(rng, state, action, params, self.static_env_params)
```

### [OpenMDAO/OpenMDAO](../../analyses/OpenMDAO__OpenMDAO.md)

- Evidence: [openmdao/utils/jax_utils.py · get_self_static_attrs / _get_self_statics_func / _static_ops = {'reshape'}](https://github.com/OpenMDAO/OpenMDAO/blob/3cd7292f29081a26a671665c567658deaf98a5ed/openmdao/utils/jax_utils.py), [openmdao/components/jax_explicit_comp.py · JaxExplicitComponent](https://github.com/OpenMDAO/OpenMDAO/blob/3cd7292f29081a26a671665c567658deaf98a5ed/openmdao/components/jax_explicit_comp.py)
- Use in training: A pattern that automatically separates environment-class settings as static to reduce causes of jit recompilation.
- Pitfalls: Recompiles when a static attribute changes - the static-attribute tuple is the jit cache key.
- Pitfalls: Ops like reshape need static arguments, so they must stay as np (excluded from jnp conversion).

### [PineTreeLabs/archimedes](../../analyses/PineTreeLabs__archimedes.md)

- Evidence: [src/archimedes/_core/_function/_compile.py · FunctionCache._specialize](https://github.com/PineTreeLabs/archimedes/blob/5a5b82dc3ee82547c58667f68179136a9d0e2914/src/archimedes/_core/_function/_compile.py)
- Use in training: Fix batch size and horizon length to prevent re-tracing
- Pitfalls: Unhashable static arguments build the key with str() - for large arrays key generation is slow with collision risk (inferred)
- Pitfalls: If shapes keep changing, re-tracing and memory grow (docs/source/gotchas.md)

```
# The key is a tuple of the argument types and the static arguments
# Only hashable objects and NumPy arrays are allowed as static arguments
static_arg_keys = tuple(
    arg if isinstance(arg, Hashable) else str(arg) for arg in static_args
```

### [arriemeijer-creator/AeroJAX](../../analyses/arriemeijer-creator__AeroJAX.md)

- Evidence: [solver/pure_functions/step.py · step_pure](https://github.com/arriemeijer-creator/AeroJAX/blob/9e4fa16d5faa7b711ed546be19afad5806562430/solver/pure_functions/step.py), [README.md · Live parameter updates](https://github.com/arriemeijer-creator/AeroJAX/blob/9e4fa16d5faa7b711ed546be19afad5806562430/README.md)
- Use in training: Keep curriculum and domain-randomization values as dynamic args and only structural choices static, so they change without recompilation.
- Pitfalls: Only rarely changing things like scheme/solver choice are static; continuous values like nu and dt are dynamic args

```
The solver checks for changes each timestep and only re-compiles when necessary.
```

### [fla-org/flash-linear-attention](../../analyses/fla-org__flash-linear-attention.md)

- Evidence: [fla/ops/common/chunk_h.py · @triton.jit(do_not_specialize=['T']) / @triton.heuristics(USE_INITIAL_STATE, STORE_FINAL_STATE)](https://github.com/fla-org/flash-linear-attention/blob/761f54ea5d590c6295c4eed0385bdece666cbf89/fla/ops/common/chunk_h.py)
- Use in training: Exclude length/batch args that change during training from specialization; only feature flags are constexpr
- Pitfalls: Triton specializes integer args by default when equal to 1 or a multiple of 16 → variable-length args require do_not_specialize

```
@triton.heuristics({'USE_INITIAL_STATE': lambda args: args['h0'] is not None,
                    'STORE_FINAL_STATE': lambda args: args['ht'] is not None})
@triton.jit(do_not_specialize=['T'])
```

### [google-deepmind/gemma](../../analyses/google-deepmind__gemma.md)

- Evidence: [gemma/gm/text/_sampler_loop.py · SamplingState.init_cache_length (Int array), _sample_loop jax.jit static_argnames=self](https://github.com/google-deepmind/gemma/blob/19e2a13999ba10b818ee128dfe33a8d50afa1684/gemma/gm/text/_sampler_loop.py)
- Use in training: Variable-length rollout generator

```
# Are converted to array to avoid re-compilation when `init_cache_length`
```

### [google/brax](../../analyses/google__brax.md)

- Evidence: [brax/training/agents/ppo/train.py · _strip_weak_type](https://github.com/google/brax/blob/e92ec419b7c03679733dd6d4f0a62ce9caa41125/brax/training/agents/ppo/train.py)
- Use in training: Fix dtype and weak_type of pytrees crossing jit function boundaries
- Pitfalls: Mixing Python floats and jnp scalars recompiles on identical shapes due to weak_type differences

```
# avoid extra jit recompilations we strip all weak types from user input
leaf = jnp.asarray(leaf); return jnp.astype(leaf, leaf.dtype)
```

### [jax-ml/jax](../../analyses/jax-ml__jax.md)

- Evidence: [jax/_src/pjit.py · _cpp_pjit_cache_fun_only = make_jit_cpp_cache(8192), _get_fastpath_data](https://github.com/jax-ml/jax/blob/a4f9a06f6efa7a90dbd88c4042f2dc60c02f17b0/jax/_src/pjit.py)
- Use in training: Fix episode length and batch (padding) and keep config values static to maintain cache hits.
- Pitfalls: Variable batch sizes and Python scalar args recompile per shape/static value

### [tensorforce/tensorforce](../../analyses/tensorforce__tensorforce.md)

- Evidence: [tensorforce/core/module.py · tf_function (function_graphs[str(graph_params)] = tf.function(..., input_signature=..., autograph=False))](https://github.com/tensorforce/tensorforce/blob/b05defa283d8054d3165740c74c6604aa38c81d4/tensorforce/core/module.py), [tensorforce/core/models/model.py · @tf_function(num_args=...) act/observe/independent_act](https://github.com/tensorforce/tensorforce/blob/b05defa283d8054d3165740c74c6604aa38c81d4/tensorforce/core/models/model.py)
- Use in training: Compile act/update as fixed-signature graphs to prevent retracing caused by batch-size and shape changes.
- Pitfalls: A separate graph is cached in advance for each combination of graph parameters (str key)

```
function_graphs[str(graph_params)] = tf.function(
    input_signature=input_signature.to_list(to_dict=dict_interface),
    autograph=False)
```

