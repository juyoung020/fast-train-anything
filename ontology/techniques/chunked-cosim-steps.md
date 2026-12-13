# Batch round trips with an external simulator into K-step chunks to amortize IPC cost (`chunked-cosim-steps`)

- Category: `training-loop`
- Bottleneck: `host-sync`, `serialization`
- Repositories: 1

Also known as: Amortize IPC cost by batching round trips with the external sim into K-step bundles

## Cases

### [LeonardoAVONI/WingLoop](../../analyses/LeonardoAVONI__WingLoop.md)

- Evidence: [README.md · either step by step or in chunks of K timesteps](https://github.com/LeonardoAVONI/WingLoop/blob/a518baff554958327f05a3b633f538789bea13fc/README.md), [WingLoop_Library/WingLoop.py · (time-stepping loop)](https://github.com/LeonardoAVONI/WingLoop/blob/a518baff554958327f05a3b633f538789bea13fc/WingLoop_Library/WingLoop.py)
- Use in training: In RL with an external binary sim, reduce process round trips via action repeat / K-step bundles
- Pitfalls: Larger K lengthens the control period, trading off control quality (same as action repeat)

