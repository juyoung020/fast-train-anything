# deepseek-ai/EPLB — expert-parallel load balancer

## Overview
The MoE expert placement algorithm actually deployed in DeepSeek-V3/R1 serving. It takes load estimates per expert (layer × expert) and returns tables (phy2log, log2phy, logcnt) that ① replicate heavy experts and ② place the replicas on GPUs in a balanced way. One code file (eplb.py). Load prediction methods (e.g. moving averages of past statistics) are out of scope.

## Speed claims
No numbers in the repository itself. Operational numbers are from the DeepInfer QA document: prefill moe_lb (slowest rank/average) 1.074 (EP4DP4), 1.045 (EP2DP2), decode 1.090.

## Techniques

### 1. Replication (redundant-expert-replication)
- Bottleneck: the GPU holding a hot expert holds back the whole step (straggler).
- Implementation: `replicate_experts`: for each remaining slot, `weight / logcnt` replicates the largest logical expert once more. This is a greedy method that reduces the maximum of "load per replica".
```python
for i in range(num_log, num_phy):
    redundant_indices = (weight / logcnt).max(dim=-1).indices
    phy2log[:, i] = redundant_indices
    logcnt[arangen, redundant_indices] += 1
```
- Effect: brings the max load / average load ratio close to 1.
- Pitfalls: replicas use weight memory. Stale statistics make it ineffective.

### 2. Fixed-count greedy packing (greedy-balanced-bin-packing)
- `balanced_packing`: in descending weight order, place into the lightest pack that still has room (LPT rule, fixed count per pack).
- Hierarchical policy (`rebalance_experts_hierarchical`): Step 1 pack groups onto nodes → Step 2 replicate within nodes → Step 3 pack replicas onto GPUs. Combined with group-limited routing (limiting the number of groups a token picks), putting the same group on the same node reduces inter-node traffic.
- Global policy: with `num_groups % num_nodes != 0`, treat it as 1 group and 1 node and call the same function (for large decode EP).
- The return value `log2phy` is an inverse table made with one scatter (-1 padding).

## Use in training
- In MoE training, rebalance every M steps with statistics from N steps (DeepInfer uses 100/1,000 and 1,000/10,000).
- Generalization: when splitting pieces with different workloads across devices, the 3 steps "replication + LPT packing + hierarchy (slow links first)".

## Verification and measurement
No tests. Checked with README example output.

## Anti-patterns
- A Python loop (layer × group): a design acceptable because rebalancing is rare. It must not be run every step (use LPLB for every batch).

## Sources
- https://github.com/deepseek-ai/EPLB/blob/d52c72d5b2f2fb4c41afbf8eb21366820239913d/eplb.py
- https://github.com/deepseek-ai/EPLB/blob/d52c72d5b2f2fb4c41afbf8eb21366820239913d/README.md
- https://github.com/deepseek-ai/DeepInfer/blob/f894829c56c72ac9cfc5ecae95fbe3583c9b0e60/doc/inference_deployment_qa.md
