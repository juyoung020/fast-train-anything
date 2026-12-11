# FA4 — exp2 일부를 MUFU 대신 FMA 다항식으로 계산해 SFU 병목 분산(ex2_emu_freq) (`exp2-polynomial-emulation`)

- 분류: `precision`
- 병목: `compute-bound`, `instruction-throughput`
- 사용 저장소: 1개

## 사례

### [Dao-AILab/flash-attention](../../analyses/Dao-AILab__flash-attention.md)

- 근거: [flash_attn/cute/softmax.py · apply_exp2_convert (ex2_emu_freq, ex2_emu_res, utils.ex2_emulation_2)](https://github.com/Dao-AILab/flash-attention/blob/b4a674a0405241d66756abe10d9e1f455145ae8c/flash_attn/cute/softmax.py), [flash_attn/cute/flash_fwd_sm100.py · self.ex2_emu_freq (config.select_ex2_emu)](https://github.com/Dao-AILab/flash-attention/blob/b4a674a0405241d66756abe10d9e1f455145ae8c/flash_attn/cute/flash_fwd_sm100.py)
- 학습에 쓰는 법: 커널이 exp/log/tanh 처리량에 막히면(ncu 의 MUFU 파이프 사용률) 일부를 다항식 FMA 로 분산
- 함정: 텐서코어가 빨라진 Blackwell 에서 MUFU(초월함수) 처리량이 병목이 된 상황 전용 — 에뮬레이션 비율은 설정으로 고름

```
if k % ex2_emu_freq < ex2_emu_freq - ex2_emu_res or j >= frg_cnt - 1 or j < ex2_emu_start_frg:
    acc_S_row_frg[k, j] = cute.math.exp2(acc_S_row_frg[k, j], fastmath=True)   # MUFU
else:
    acc_S_row_frg[k, j], acc_S_row_frg[k+1, j] = utils.ex2_emulation_2(...)     # FMA 다항식, 2개씩
```

