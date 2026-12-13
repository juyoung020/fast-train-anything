# tayalmanan28/MuJoCo-Tutorial analysis

## Overview
A MuJoCo educational repository. Notebooks 00~10 + 18 `examples/`. The acceleration-related ones are `07_mjx.ipynb`, `examples/mjx_parallel.py`, `10_troubleshooting.ipynb` "Problem 7". commit 7cb080d.

## Speed claims
| Claim | Source | Notes |
|---|---|---|
| No fixed numbers | - | The notebook prints steps/sec at run time. Only a recommendation of "Ideal batch size: 1024–8192" |

## Techniques
1. **jit + vmap + scan**: `examples/mjx_parallel.py`: `mjx.put_model/put_data` → batch initial states with `jax.vmap(lambda vel: mjx_data.replace(qvel=vel))` → 100 steps with `lax.scan` → vmap that function. The model is shared (`in_axes=(None, 0)`).
2. **Measurement**: exclude the first jit call, time after `block_until_ready()`.
3. **Render decimation**: transfer to the CPU with `mjx.get_data_into` and render only every 5 steps.
4. **Performance tips (notebook 10)**: no rendering every step, dt 0.005 if stable, reduce geoms and contacts, MJX for RL, avoid Python loops around mj_step.

## Anti-patterns
- `domain_randomization.py`: per episode, `MjModel.from_xml_string` is reparsed + the renderer is recreated. `model.opt.gravity` and others can be changed as is, so they only need to be created once.
- The batch throughput in notebook 07 calls once per step with a Python for loop: not compared with the scan version.

## Sources
- https://github.com/tayalmanan28/MuJoCo-Tutorial/blob/7cb080d2e68194576275880c825a4cea79b426e7/examples/mjx_parallel.py
- https://github.com/tayalmanan28/MuJoCo-Tutorial/blob/7cb080d2e68194576275880c825a4cea79b426e7/tutorial/07_mjx.ipynb
- https://github.com/tayalmanan28/MuJoCo-Tutorial/blob/7cb080d2e68194576275880c825a4cea79b426e7/tutorial/10_troubleshooting.ipynb
- https://github.com/tayalmanan28/MuJoCo-Tutorial/blob/7cb080d2e68194576275880c825a4cea79b426e7/examples/domain_randomization.py
