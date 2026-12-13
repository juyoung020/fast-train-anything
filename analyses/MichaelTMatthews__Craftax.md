# MichaelTMatthews/Craftax — JAX open-ended environment

## Overview
The extended Crafter in pure JAX. gymnax interface, symbolic and pixel observations, two variants with and without auto-reset.

## Techniques
1. **pad-dynamic-slice-view**: [renderer.py](https://github.com/MichaelTMatthews/Craftax/blob/d8499d3da008f21c8b67404aae72551c9b1d636a/craftax/craftax/renderer.py): pad the map by MAX_OBS_DIM+2, extract the view with `dynamic_slice`, `one_hot`.
2. **scan-over-classes-mask-composite**: the pixel render accumulates mask × texture per block type via scan. Symbolic is cheap for training.
3. **StaticEnvParams/EnvParams split**: [craftax_symbolic_env.py](https://github.com/MichaelTMatthews/Craftax/blob/d8499d3da008f21c8b67404aae72551c9b1d636a/craftax/craftax/envs/craftax_symbolic_env.py).
4. **NoAutoReset variant**: lets the trainer manage the heavy world_gen through a reset pool.

## Anti-patterns
README: first render compile about 30 s, first action about 20 s.

## Sources
- https://github.com/MichaelTMatthews/Craftax/blob/d8499d3da008f21c8b67404aae72551c9b1d636a/craftax/craftax/renderer.py
- https://github.com/MichaelTMatthews/Craftax/blob/d8499d3da008f21c8b67404aae72551c9b1d636a/craftax/craftax/envs/craftax_symbolic_env.py
