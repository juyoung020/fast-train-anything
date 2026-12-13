# Reference document: Podracer (Anakin/Sebulba) · SEED RL
Source: https://arxiv.org/abs/2104.06272, https://arxiv.org/abs/1910.06591
- Anakin: environments in JAX, `vmap(step_and_update)` → `fori_loop` → `pmap`. The host CPU only schedules. On a Colab 8-core TPU, a small network + gridworld "5 million steps per second", a meta-learning case on 16 cores "over 3 million steps per second", about 100 dollars for 24 hours.
- Sebulba: the 8 cores per host are split into actor and learner cores, one Python thread per actor core steps a batch of environments, and trajectories are sent directly between devices. Atari 200 million frames in about 1 hour on 8 cores (about 2.88 dollars), "43 million frames per second" on 2048 cores (Pong in under a minute). Throughput rises as the actor batch goes 32→128 (the "200 frames per second" in the text is as printed in the PDF; the unit is doubtful).
- For data efficiency, increase network size instead of batch to raise TPU utilization.
- SEED: centralizes inference on the learner + optimized communication, "millions of frames per second", "40% to 80% cost reduction".
Connected techniques: actor-learner-device-split, central-batched-inference, gpu-resident-rollout
