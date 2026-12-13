# bold-lab-ai/JaxMARL — JAX multi-agent environments and baselines

## Overview
MPE, SMAX, Overcooked, Hanabi, MABrax, etc. + IPPO/MAPPO/QMIX (baselines/). No throughput numbers in the repository.

## Techniques
1. **pairwise-vmap-masked-forces**: [simple.py](https://github.com/bold-lab-ai/JaxMARL/blob/3f4f3d3fc5de08cf179b6dae7db68d40abe85b5f/jaxmarl/environments/mpe/simple.py) double vmap n×n, `skip = idx_b <= idx_a` select, softplus (logaddexp) penetration force. Half is wasted; beware of select NaN.
2. **fixed-step-integration**: fixed dt, damping and max-speed select clamps.

## Anti-patterns
"BUG" notes remain in comments. select computes both sides → risk of 0/0 NaN gradients.

## Sources
- https://github.com/bold-lab-ai/JaxMARL/blob/3f4f3d3fc5de08cf179b6dae7db68d40abe85b5f/jaxmarl/environments/mpe/simple.py
