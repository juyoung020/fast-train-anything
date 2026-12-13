# Newly joined inference instances receive weights from existing instances' CPU via RDMA P2P (Mooncake transfer engine) (`p2p-weight-transfer-elastic-join`)

- Category: `communication-overlap`
- Bottleneck: `load-imbalance`, `network-bandwidth`
- Repositories: 1

Also known as: Newly joined inference instances receive weights over RDMA P2P (Mooncake transfer engine) from existing instances' CPUs, with optimized bucket assignment per sender/receiver pair

## Cases

### [MoonshotAI/checkpoint-engine](../../analyses/MoonshotAI__checkpoint-engine.md)

- Evidence: [checkpoint_engine/p2p_store.py · P2PStore](https://github.com/MoonshotAI/checkpoint-engine/blob/0ac607299eb711cdd6b164e9eba04a7ade9cf98b/checkpoint_engine/p2p_store.py), [README.md · Optimized P2P Bucket Assignment](https://github.com/MoonshotAI/checkpoint-engine/blob/0ac607299eb711cdd6b164e9eba04a7ade9cf98b/README.md)
- Effect: claim: Kimi-K2 FP8 16 GPUs update 17.49s (broadcast 14.36s); source: README.md; conditions: 16xH20 TP16
- Use in training: Lets rollout instances restarted after failure or elastically scaled catch up without affecting running instances.
- Pitfalls: XPU does not support P2P

