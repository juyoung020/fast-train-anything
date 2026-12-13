# During gradient accumulation sync DP gradients only on the last microbatch (no_sync / set_requires_gradient_sync) (`ddp-no-sync-grad-accumulation`)

- Category: `communication-overlap`
- Bottleneck: `communication`, `host-sync`
- Repositories: 6

Also known as: During gradient accumulation set require_backward_grad_sync=True only on the last microstep / During gradient accumulation, synchronize DP gradients only on the last micro-batch (no_sync / set_requires_gradient_sync) / FSDP no_sync during gradient accumulation except for the last microbatch / Skip all-reduce with DDP no_sync on intermediate gradient-accumulation steps / Skip the all-reduce for N-1 gradient-accumulation steps with no_sync() / accumulate() sets sync_gradients from step % num_steps; microbatches needing no sync skip all-reduce via DDP no_sync / FSDP2 set_requires_gradient_sync(False)

## Cases

### [huggingface/accelerate](../../analyses/huggingface__accelerate.md)

- Evidence: [src/accelerate/accelerator.py · Accelerator.accumulate / _do_sync / no_sync](https://github.com/huggingface/accelerate/blob/bcc1fe6c8a53945effd3987caf6ee2069148ae84/src/accelerate/accelerator.py)
- Use in training: Communicate only once per k gradient accumulations; multi-GPU fine-tuning bottlenecked by communication
- Pitfalls: sync_each_batch=True saves memory but loses the communication-skipping gain
- Pitfalls: Forced sync on the dataloader's last batch even mid-accumulation (end_of_dataloader)

```
self.gradient_state._set_sync_gradients((self.step % self.gradient_state.num_steps) == 0)
...
if self.is_fsdp2:
    model.set_requires_gradient_sync(False)
```

### [karpathy/nanoGPT](../../analyses/karpathy__nanoGPT.md)

- Evidence: [train.py · model.require_backward_grad_sync = (micro_step == gradient_accumulation_steps - 1)](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py)
- Use in training: Cuts all-reduce count by the number of accumulation steps.
- Pitfalls: The official way is the no_sync() context — setting the flag directly depends on an internal attribute (comment).

### [llnl/professor](../../analyses/llnl__professor.md)

- Evidence: [src/professor/mltrainer.py · main (should_update_weights, model.no_sync)](https://github.com/llnl/professor/blob/975725b04c3bfe1233cfe448ef41852bc36ec8d0/src/professor/mltrainer.py)
- Use in training: When splitting a large effective batch into microbatches, communicate only on the last microbatch.
- Pitfalls: The leftover group at epoch end must be divided by accumulation_group_size for a correct mean (code handles it).

```
sync_context = contextlib.nullcontext()
if not should_update_weights:
    sync_context = model.no_sync()
with sync_context:
    ...
    scaled_loss = loss / accumulation_group_size
    scaled_loss.backward()
```

### [mlfoundations/open_lm](../../analyses/mlfoundations__open_lm.md)

- Evidence: [open_lm/train.py · train_one_epoch](https://github.com/mlfoundations/open_lm/blob/9bb92ef1689333534b7057942a20d18a46d1fa52/open_lm/train.py)
- Use in training: Do not reduce-scatter at every accumulation step.
- Pitfalls: FSDP no_sync keeps unsharded gradients so memory grows

```
if isinstance(model, FSDP) and ii != args.accum_freq - 1:
    maybe_no_sync = model.no_sync
```

### [stanford-cs336/assignment2-systems](../../analyses/stanford-cs336__assignment2-systems.md)

- Evidence: [https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html · Skip unnecessary all-reduce if training with DistributedDataParallel and gradient accumulation](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html)
- Use in training: Reduce communication count in large effective-batch RL updates
- Pitfalls: Too many accumulation steps slows training itself - HF - first use the max batch that fits the GPU (4x16 rather than 1x64)

### [verl-project/verl](../../analyses/verl-project__verl.md)

- Evidence: [docs/perf/perf_tuning.rst · Reduce FSDP gradient synchronization during gradient accumulation](https://github.com/verl-project/verl/blob/bb7ae42ac4a935d43973ac60b1470db97e08dc49/docs/perf/perf_tuning.rst)
- Effect: claim: Gradient synchronization M times -> 1 per M micro-batches, numerically identical; source: docs/perf/perf_tuning.rst; conditions: FSDP1/FSDP2
- Use in training: Reduce the number of reduce-scatters in PPO updates with many micro-batches
- Pitfalls: Holding unsharded gradients until the end can greatly increase peak memory

