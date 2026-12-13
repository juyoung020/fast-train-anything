# Learn rounding direction (floor+p) with p=clamp(sigmoid(v)(ζ-γ)+γ,0,1), harden to p>0.5 at eval (AdaRound) (`learned-rounding-hard-sigmoid`)

- Category: `quantization`
- Bottleneck: `correctness-risk`
- Repositories: 1

Also known as: Make the rounding direction (floor+p) a learnable p=clamp(sigmoid(v)(ζ-γ)+γ,0,1) and harden it to p>0.5 at evaluation (AdaRound)

## Cases

### [Xilinx/brevitas](../../analyses/Xilinx__brevitas.md)

- Evidence: [src/brevitas/core/function_wrapper/learned_round.py · LearnedRoundHardSigmoid](https://github.com/Xilinx/brevitas/blob/47d3b31ccdc23d6e0af8c6ddb31efd3abb5b9344/src/brevitas/core/function_wrapper/learned_round.py)
- Use in training: When lowering a trained policy network to low bits, train only the rounding direction briefly with a per-layer output-reconstruction loss
- Pitfalls: Stretch with ζ=1.1, γ=-0.1 then clamp so that p actually reaches 0/1 (a zero-gradient point appears)
- Pitfalls: A regularization term must push p toward 0/1 so the hardening error at evaluation is small

```
p = torch.sigmoid(p)
p = p * (self.learned_round_zeta - self.learned_round_gamma) + self.learned_round_gamma
p = torch.clamp(p, 0.0, 1.0)
if not self.training:
    return p > 0.5
...
def round_forward(self, x, p): return floor_ste(x) + p
```

