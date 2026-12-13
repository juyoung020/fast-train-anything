# Forward/backward scan kernels fusing minGRU gate, highway, and reset (including tiled shared-memory variant) (`mingru-fused-scan`)

- Category: `kernel-fusion`
- Bottleneck: `launch-overhead`, `memory-roundtrip`
- Repositories: 1

Also known as: Fused forward/backward scan kernels for minGRU gate, highway and reset (including a tiled shared-memory variant)

## Cases

### [PufferAI/PufferLib](../../analyses/PufferAI__PufferLib.md)

- Evidence: [src/algo.cu · mingru_gate, mingru_scan_forward, mingru_scan_forward_row (MINGRU_TILE __shared__)](https://github.com/PufferAI/PufferLib/blob/64e45702080a4fd60873ba0fbd0de6f08a16520b/src/algo.cu)
- Use in training: In recurrent policies, use minGRU, whose gates depend only on the input, instead of LSTM, and train with a single scan kernel
- Pitfalls: The training scan must round the state to the same storage precision as the rollout to match the old logprob

```
float h_tilde = (hv >= 0.0f) ? hv + 0.5f : sigmoid(hv);
ht = lerp(ht, h_tilde, sigmoid(gv));
out[cur] = from_float(lerp(xv, ht, sigmoid(pv)));
ht = to_float(from_float(ht));   // matches rollout precision
```

