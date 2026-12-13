# defaultdict.__missing__ inspects only first-seen types to register handlers; later the same type costs one dict lookup (static methods avoid binding cost) (`self-registering-type-dispatch`)

- Category: `jit-compilation`
- Bottleneck: `python-overhead`
- Repositories: 1

Also known as: Register a handler by checking only the first-seen type via defaultdict.__missing__, then a single dict lookup for the same type afterward (binding cost removed with static methods)

## Cases

### [Pyomo/pyomo](../../analyses/Pyomo__pyomo.md)

- Evidence: [pyomo/repn/util.py · BeforeChildDispatcher.__missing__ / register_dispatcher, ExitNodeDispatcher](https://github.com/Pyomo/pyomo/blob/f5a9400141d36269810ce104f17e89fb9c95a912/pyomo/repn/util.py)
- Use in training: When traversing heterogeneous Python-side object trees (observation construction, reward terms), use a type->function cache instead of an isinstance chain

```
def __missing__(self, key):
    return self.register_dispatcher
# As the callback is added to the dict, no type will incur the overhead of
# register_dispatcher more than once.
```

