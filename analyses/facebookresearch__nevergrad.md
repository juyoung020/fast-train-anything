# facebookresearch/nevergrad

## Overview
Meta's gradient-free optimization library. The performance-relevant core is (1) NGOpt, which chooses an algorithm from problem properties, budget and parallelism, and (2) ask/tell asynchronous parallel execution and adaptive polling. relevance partial: HPO and black-box search efficiency rather than speeding up training itself.

## Techniques
1. **NGOpt automatic selection (problem-class-algorithm-dispatch)**: noisy + discrete → DiscreteOnePlusOne/CMA, real noisy continuous → TBPSA, workers > budget/5 → MetaRecentering/NaiveTBPSA, sequential large budget high dimension → ChainCMAPowell, small budget → Cobyla/OnePlusOne, otherwise MetaCMA/DE.
2. **Steady-state parallelism (async-parallel-trial-workers)**: with batch_mode=False, ask immediately for every empty slot.
3. **Adaptive polling (adaptive-poll-interval)**: reduces synchronization: the Sleeper sleeps for the recent mean job time / 10.

## Use in training
Use NGOpt with a specified worker count for nondifferentiable search such as reward weights and curriculum parameters. Note that the algorithm changes when parallelism is large.

## Sources
- https://github.com/facebookresearch/nevergrad/blob/25945f4b5b2bf9e5e9c966104eb06673a59d4798/nevergrad/optimization/optimizerlib.py
- https://github.com/facebookresearch/nevergrad/blob/25945f4b5b2bf9e5e9c966104eb06673a59d4798/nevergrad/optimization/base.py
- https://github.com/facebookresearch/nevergrad/blob/25945f4b5b2bf9e5e9c966104eb06673a59d4798/nevergrad/common/tools.py
