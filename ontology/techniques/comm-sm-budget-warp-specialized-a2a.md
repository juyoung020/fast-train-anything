# All-to-all kernel limited to 20 of 132 SMs (10 channels) with warp specialization (IB send, IB→NVLink forward, NVLink receive warp counts tuned dynamically) (`comm-sm-budget-warp-specialized-a2a`)

- Category: `communication-overlap`
- Bottleneck: `communication`, `compute-bound`
- Repositories: 1

Also known as: Run the all-to-all kernel on only 20 of 132 SMs (10 channels) with warp specialization (dynamic adjustment of the number of IB-send, IB->NVLink-forward and NVLink-receive warps), and cut L2 use with custom PTX and chunk-size tuning

## Cases

### [ref/deepseek](../../analyses/ref__deepseek.md)

- Evidence: [https://arxiv.org/abs/2412.19437 · 3.2.2 Efficient Implementation of Cross-Node All-to-All](https://arxiv.org/abs/2412.19437)
- Effect: claim: Saturates IB and NVLink with 20 SMs; source: https://arxiv.org/abs/2412.19437; conditions: H800
- Use in training: Set a budget for how many compute SMs a communication kernel takes and overlap (released as DeepEP).

