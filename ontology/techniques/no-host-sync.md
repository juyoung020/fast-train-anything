# Remove .item/.tolist/nonzero/print (`no-host-sync`)

- Category: `launch-sync`
- Bottleneck: `activation-memory`, `gpu-idle`, `host-sync`, `launch-overhead`
- Repositories: 10

Also known as: Accept epsilon as a 0-d tensor to avoid float() sync / Accumulate on GPU instead of .item() every step and read once per epoch / Document the nonzero sync in reset mask→indices and bypass it via a mask-based reset hook (returning None) / Label range check with a torch._assert_async device assertion (no host synchronization) / Make the chunked loss accumulator a GPU scalar from the start to avoid CPU→GPU scalar copies (host sync) in the chunk loop; compute grad per chunk immediately so logits are not kept / Pass the AMP overflow-check result to the next kernel through device-memory noop_flag so it skips itself / Remove hidden synchronizations such as .item()/.cpu()/nonzero/printing CUDA tensors / Replace per-column perm[column].item() (stream drain + host block) with one tolist() integer table per module / Submit batches of up to 64 steps, with divergence checks at the end of a batch and fan feedback on the device / th.no_grad during rollout + only actions go cpu().numpy()

## Cases

### [DLR-RM/stable-baselines3](../../analyses/DLR-RM__stable-baselines3.md)

- Evidence: [stable_baselines3/common/on_policy_algorithm.py · OnPolicyAlgorithm.collect_rollouts](https://github.com/DLR-RM/stable-baselines3/blob/928637704bac7a3334a82c5f01b5f022d514384c/stable_baselines3/common/on_policy_algorithm.py)
- Use in training: Use no_grad for rollout inference to prevent graph construction.
- Pitfalls: Per-step GPU->CPU action transfer is unavoidable - env is NumPy so the sync cannot be removed

### [InternLM/xtuner](../../analyses/InternLM__xtuner.md)

- Evidence: [xtuner/v1/loss/chunk_loss.py · ChunkLoss.forward](https://github.com/InternLM/xtuner/blob/81d29f6eba845158c16f8219a8e3777d07ea1bcc/xtuner/v1/loss/chunk_loss.py)
- Use in training: Cut both memory and sync in large-vocab LM head loss
- Pitfalls: head_bias not supported
- Pitfalls: finishes backward within forward, so mixing with activation checkpoint recompute computes twice

```
# A CPU scalar copied to CUDA would synchronize the host before the chunk loop.
accumulated_loss = torch.zeros((), device=device)
...
chunk_grad_input, chunk_grad_weight = grad(chunk_loss, (hidden_states_chunk, head_weight), allow_unused=True)
accumulated_loss.add_(chunk_loss)
```

### [ModelCloud/GPTQModel](../../analyses/ModelCloud__GPTQModel.md)

- Evidence: [gptqmodel/quantization/gptq.py · _static_group_of_column](https://github.com/ModelCloud/GPTQModel/blob/1165802e35751d3914929233385057207e74079a/gptqmodel/quantization/gptq.py)
- Use in training: Replace an in-loop .item() with a single device read outside the loop

```
# Resolving one column per iteration through ``perm[column].item()`` is an ``aten::_local_scalar_dense``
# call, which on CUDA drains the stream and blocks the host once per column (#5720).
return [int(source_column) // group_size for source_column in static_group_perm.tolist()]
```

### [NVIDIA/apex](../../analyses/NVIDIA__apex.md)

- Evidence: [csrc/multi_tensor_apply.cuh · noop_flag](https://github.com/NVIDIA/apex/blob/dd26d1c2da71fe2b93242976c2e1c69b7e4dc991/csrc/multi_tensor_apply.cuh)
- Use in training: Scaler inf check via a device flag without .item()

### [facebookresearch/optimizers](../../analyses/facebookresearch__optimizers.md)

- Evidence: [distributed_shampoo/preconditioner/matrix_functions.py · _matrix_perturbation](https://github.com/facebookresearch/optimizers/blob/2837ffc80e1b50f325821b53bd6d8ac8247dbae1/distributed_shampoo/preconditioner/matrix_functions.py)
- Use in training: Find hidden .item()/comparisons inside optimizers and replace them with tensor ops.
- Pitfalls: Even comparing a tensor epsilon to 0 syncs — fast path only when it is the Python literal 0

```
if isinstance(epsilon, (int, float)) and epsilon == 0: return A
return A + epsilon * identity if isinstance(epsilon, Tensor) else A.add(identity, alpha=epsilon)
```

### [isaac-sim/IsaacLab](../../analyses/isaac-sim__IsaacLab.md)

- Evidence: [source/isaaclab/isaaclab/envs/direct_rl_env.py · DirectRLEnv._reset_envs_from_buffer (docstring "CUDA environments synchronize while determining the dynamic output size of torch.Tensor.nonzero")](https://github.com/isaac-sim/IsaacLab/blob/fc1f5ea4b6066913c85529761e748186f255189b/source/isaaclab/isaaclab/envs/direct_rl_env.py)
- Use in training: Handling resets via masks (where) removes one GPU→CPU sync per step
- Pitfalls: If final_obs capture or RTX reset re-render is enabled, indices are needed and bypass is impossible

```
reset_env_ids = self.reset_buf.nonzero(as_tuple=False).squeeze(-1).int()
# Tasks with backend-native mask reset support may override this hook and return None
```

### [llnl/professor](../../analyses/llnl__professor.md)

- Evidence: [src/professor/mltrainer.py · main (train_loss_gpu, training_losses_gpu)](https://github.com/llnl/professor/blob/975725b04c3bfe1233cfe448ef41852bc36ec8d0/src/professor/mltrainer.py)
- Use in training: Accumulate RL/supervised log metrics (loss, return) in device tensors and read them once per log interval.
- Pitfalls: Max-type metrics like linf must be accumulated on device with torch.maximum.

```
# Training metrics are accumulated on-GPU during the epoch and
# copied to the host exactly once (after the step loop). This
# avoids a device->host sync on every step, which otherwise
# stalls the pipeline. Values are identical to the per-step sum.
train_loss_gpu += losses["l1-sum"]
...
train_loss = train_loss_gpu.item()
```

### [stanford-cs336/assignment2-systems](../../analyses/stanford-cs336__assignment2-systems.md)

- Evidence: [https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html · Avoid unnecessary CPU-GPU synchronization](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html)
- Use in training: Make logging output and early-stop judgments in the training loop periodic and asynchronous

### [tangency-labs/fieldcraft](../../analyses/tangency-labs__fieldcraft.md)

- Evidence: [docs/manual/fluid/gpu.md · Limitations (instability noticed at the end of a chunk of up to 64 steps); fan_partials/fan_update](https://github.com/tangency-labs/fieldcraft/blob/dbb53a530d0bc577d89ce1a2c39973b3c30b9151/docs/manual/fluid/gpu.md), [crates/lbm/src/backend.rs · Backend::advance](https://github.com/tangency-labs/fieldcraft/blob/dbb53a530d0bc577d89ce1a2c39973b3c30b9151/crates/lbm/src/backend.rs)
- Use in training: Run RL environment steps K at a time on the device and read the termination and divergence flags only once at the end of the batch.
- Pitfalls: Runs under 10k steps read back the force history every step, one step per submission, so throughput falls far short of the table (stated in the docs).

### [unslothai/unsloth](../../analyses/unslothai__unsloth.md)

- Evidence: [unsloth/kernels/cross_entropy_loss.py · _check_ce_labels](https://github.com/unslothai/unsloth/blob/33241dcae03a0f75b42e5e8887ac6fb4c4b57653/unsloth/kernels/cross_entropy_loss.py)
- Use in training: Validate loss inputs on the GPU without .item() so the step pipeline is not cut
- Pitfalls: Can be turned off with UNSLOTH_CE_CHECK_LABELS=0

```
bad = (labels != -100) & ((labels < 0) | (labels >= vocab_size))
ok = torch.logical_not(bad.any())
torch._assert_async(ok, "Unsloth: cross entropy label out of bounds ...")
```

