# Sebulba: split 8 TPU cores per host into actor and learner cores, trajectories sent device to device (`actor-learner-device-split`)

- Category: `async-pipelining`
- Bottleneck: `gpu-idle`, `host-sync`, `pcie-transfer`
- Repositories: 2

Also known as: Sebulba: split the 8 TPU cores per host into actor cores and learner cores with trajectories sent directly between devices; Anakin: the environment too in JAX via vmap -> fori_loop -> pmap / Split devices into actor and learner sets and run them concurrently in threads (Sebulba) — overlaps collection and update to remove GPU idle

## Cases

### [EdanToledo/Stoix](../../analyses/EdanToledo__Stoix.md)

- Evidence: [stoix/systems/ppo/sebulba/ff_ppo.py · get_actor_thread / get_learner_thread (threading.Thread), config.arch.actor.device_ids, learner_devices](https://github.com/EdanToledo/Stoix/blob/8fff19c94a478c1e1ff75fbf10396d488aa25d70/stoix/systems/ppo/sebulba/ff_ppo.py), [stoix/utils/sebulba_utils.py · OnPolicyPipeline, ParameterServer](https://github.com/EdanToledo/Stoix/blob/8fff19c94a478c1e1ff75fbf10396d488aa25d70/stoix/utils/sebulba_utils.py)
- Use in training: With CPU sim + multiple GPUs, pipeline one GPU for inference only and the rest for training
- Pitfalls: each actor's policy version lags the learner by 1 (policy lag) — record versions even for on-policy

```
sharded_traj_storage = PPOTransition(*[jax.device_put_sharded(x, devices=learner_devices)
                                       for x in partitioned_traj_storage])
success = rollout_pipeline.send_rollout(thread_lifetime.id, payload)
```

### [ref/google](../../analyses/ref__google.md)

- Evidence: [https://arxiv.org/abs/2104.06272 · Anakin / Sebulba](https://arxiv.org/abs/2104.06272)
- Effect: claim: Anakin 5M steps/s on 8-core Colab TPU; Sebulba 200M Atari frames in ~1h on 8 cores, 43M frames/s on 2048 cores; source: https://arxiv.org/abs/2104.06272; conditions: TPU v3
- Use in training: Sebulba for CPU environments, Anakin for JAX environments

