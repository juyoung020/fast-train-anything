# Set PyTorch CPU thread count with --num-threads (`torch-num-threads-control`)

- Category: `thread-sync-reduction`
- Bottleneck: `load-imbalance`, `thread-oversubscription`
- Repositories: 1

## Cases

### [DLR-RM/rl-baselines3-zoo](../../analyses/DLR-RM__rl-baselines3-zoo.md)

- Evidence: [rl_zoo3/train.py · th.set_num_threads(args.num_threads)](https://github.com/DLR-RM/rl-baselines3-zoo/blob/d802099afb5ad62f75a0336e922416316162c07c/rl_zoo3/train.py)
- Use in training: When training several small MLP policies in parallel on CPU, limit threads per process to 1-2.
- Pitfalls: Leaving the default thread count when running several experiments at once oversubscribes cores

