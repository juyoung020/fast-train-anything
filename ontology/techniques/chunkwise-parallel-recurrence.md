# 청크(BT) 마다 상태 h[BK,BV] 를 FP32 레지스터에 두고 h ← decay·h + K^T V 를 tl.dot 으로, 청크 경계 h 만 저장(BS 간격) (`chunkwise-parallel-recurrence`)

- 분류: `algo-selection`
- 병목: `activation-memory`, `iteration-count`, `memory-roundtrip`, `tensor-core-underuse`
- 사용 저장소: 2개

다른 이름: Mamba-2 SSD — 청크 내부는 행렬곱(텐서코어), 청크 간 상태만 순차 전달하는 5단 분해(cumsum→chunk_state→state_passing→bmm→chunk_scan) / 청크(BT) 마다 상태 h[BK,BV] 를 FP32 레지스터에 두고 h ← decay·h + K^T V 를 tl.dot 으로, 청크 경계 h 만 저장(BS 간격)

## 사례

### [fla-org/flash-linear-attention](../../analyses/fla-org__flash-linear-attention.md)

- 근거: [fla/ops/common/chunk_h.py · chunk_fwd_kernel_h](https://github.com/fla-org/flash-linear-attention/blob/761f54ea5d590c6295c4eed0385bdece666cbf89/fla/ops/common/chunk_h.py)
- 학습에 쓰는 법: 감쇠가 있는 선형 순환(할인 누적, 적격 흔적)을 청크 행렬곱으로 바꿔 텐서코어 사용
- 함정: 부분 청크 끝에서 b_g_last - b_g 가 양수가 되어 exp2 오버플로 → 0*inf=nan, tl.where 로 마스크(코드 주석)
- 함정: 오프셋 계산은 int64 로(긴 시퀀스 오버플로)

```
b_h = tl.zeros([BK, BV], dtype=tl.float32)
for i_t in range(NT):
    if i_t_int64 % NTS == 0: tl.store(p_h, b_h.to(...))        # BS 마다만 상태 저장
    b_h *= exp2(b_g_last)                                       # 청크 끝 누적 감쇠
    b_v = (b_v * exp2(b_g_last - b_g)[:, None]).to(b_v.dtype)  # 청크 내 상대 감쇠
    b_h += tl.dot(b_k, b_v)
```

### [state-spaces/mamba](../../analyses/state-spaces__mamba.md)

- 근거: [mamba_ssm/ops/triton/ssd_combined.py · _mamba_chunk_scan_combined_fwd](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/mamba_ssm/ops/triton/ssd_combined.py), [mamba_ssm/ops/triton/ssd_state_passing.py · _state_passing_fwd](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/mamba_ssm/ops/triton/ssd_state_passing.py)
- 학습에 쓰는 법: 순환을 "청크 내 병렬 행렬곱 + 청크 간 짧은 순차" 로 바꾸면 스캔보다 텐서코어를 쓸 수 있음
- 함정: 청크 크기는 텐서코어 효율(크게)과 청크 내 O(C^2) 비용(작게)의 절충

