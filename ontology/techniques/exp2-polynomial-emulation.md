# FA4: compute part of exp2 with FMA polynomials instead of MUFU to spread the SFU bottleneck (ex2_emu_freq) (`exp2-polynomial-emulation`)

- Category: `precision`
- Bottleneck: `compute-bound`, `instruction-throughput`
- Repositories: 1

Also known as: FA4 - compute some exp2 with FMA polynomials instead of MUFU to spread the SFU bottleneck (ex2_emu_freq)

## Cases

### [Dao-AILab/flash-attention](../../analyses/Dao-AILab__flash-attention.md)

- Evidence: [flash_attn/cute/softmax.py · apply_exp2_convert (ex2_emu_freq, ex2_emu_res, utils.ex2_emulation_2)](https://github.com/Dao-AILab/flash-attention/blob/b4a674a0405241d66756abe10d9e1f455145ae8c/flash_attn/cute/softmax.py), [flash_attn/cute/flash_fwd_sm100.py · self.ex2_emu_freq (config.select_ex2_emu)](https://github.com/Dao-AILab/flash-attention/blob/b4a674a0405241d66756abe10d9e1f455145ae8c/flash_attn/cute/flash_fwd_sm100.py)
- Use in training: If a kernel is bound by exp/log/tanh throughput (MUFU pipe utilization in ncu), offload part to polynomial FMA
- Pitfalls: Specifically for Blackwell where faster tensor cores make MUFU (transcendental) throughput the bottleneck - emulation ratio is configurable

```
if k % ex2_emu_freq < ex2_emu_freq - ex2_emu_res or j >= frg_cnt - 1 or j < ex2_emu_start_frg:
    acc_S_row_frg[k, j] = cute.math.exp2(acc_S_row_frg[k, j], fastmath=True)   # MUFU
else:
    acc_S_row_frg[k, j], acc_S_row_frg[k+1, j] = utils.ex2_emulation_2(...)     # FMA polynomial, two at a time
```

