# device_train_microbatch_size='auto' (`oom-adaptive-microbatch`)

- Category: `memory-saving`
- Bottleneck: `developer-time`, `memory-capacity`
- Repositories: 1

Also known as: device_train_microbatch_size='auto' - catch a CUDA OOM, halve the microbatch and rerun the same step, with OOM on other ranks also synchronized

## Cases

### [mosaicml/composer](../../analyses/mosaicml__composer.md)

- Evidence: [composer/trainer/trainer.py · _is_cuda_oom / _adjust_device_train_microbatch_size](https://github.com/mosaicml/composer/blob/6405188805a0054b4551ec49e4919c54c971d0e8/composer/trainer/trainer.py)
- Use in training: Automatically find the maximum microbatch per GPU.
- Pitfalls: With FSDP the synchronization hooks must be re-registered (_readd_fsdp_sync_hooks)

