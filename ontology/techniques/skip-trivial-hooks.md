# Drop entity hooks with empty bodies (bytecode comparison) from registration to remove call overhead (`skip-trivial-hooks`)

- Category: `training-loop`
- Bottleneck: `python-overhead`
- Repositories: 1

## Cases

### [google-deepmind/dm_control](../../analyses/google-deepmind__dm_control.md)

- Evidence: [dm_control/composer/environment.py · _callable_is_trivial / _EnvironmentHooks.refresh_entity_hooks](https://github.com/google-deepmind/dm_control/blob/21a9dec6f27944d357ac10dd67188de049e6ac70/dm_control/composer/environment.py)
- Use in training: In plugin/callback-structured envs, prefilter default no-op callbacks to cut calls per step
- Pitfalls: Empty-function bytecode differs per Python version, so comparison constants are built at runtime

```
def _callable_is_trivial(f):
    return (f.__code__.co_code == _EMPTY_CODE or
            f.__code__.co_code == _EMPTY_WITH_DOCSTRING_CODE)
# Ignore any hook that is a no-op to avoid function call overhead.
```

