# 역전파에서 저장한 L로 P를 다시 계산(활성 저장 대신 재계산) (`recompute-in-backward`)

- 분류: `memory-saving`
- 병목: `activation-memory`, `memory-bandwidth`
- 사용 저장소: 3개

다른 이름: 순방향에서 중간 상태 h 를 저장하지 않고 역전파에서 재계산(역방향 스캔 reverse_scan.cuh) / 역전파에서 P=softmax(QK^T) 를 저장하지 않고 LSE 로 재계산, dQ 는 FP32 누산 버퍼에 atomic 후 후처리 / 역전파에서 저장한 L로 P를 다시 계산(활성 저장 대신 재계산)

## 사례

### [Dao-AILab/flash-attention](../../analyses/Dao-AILab__flash-attention.md)

- 근거: [hopper/flash_bwd_kernel_sm90.h · FlashAttnBwdSm90](https://github.com/Dao-AILab/flash-attention/blob/b4a674a0405241d66756abe10d9e1f455145ae8c/hopper/flash_bwd_kernel_sm90.h), [hopper/flash_bwd_postprocess_kernel.h · dQaccum 변환](https://github.com/Dao-AILab/flash-attention/blob/b4a674a0405241d66756abe10d9e1f455145ae8c/hopper/flash_bwd_postprocess_kernel.h), [hopper/flash_bwd_preprocess_kernel.h · dO·O 점곱(D) 사전계산](https://github.com/Dao-AILab/flash-attention/blob/b4a674a0405241d66756abe10d9e1f455145ae8c/hopper/flash_bwd_preprocess_kernel.h)
- 학습에 쓰는 법: 메모리 큰 중간값(N^2)은 저장 대신 통계(LSE)만 저장하고 역전파에서 재계산
- 함정: dQ atomic 누적은 합 순서 비결정 → 결정적 모드 별도 필요

### [stanford-cs336/assignment2-systems](../../analyses/stanford-cs336__assignment2-systems.md)

- 근거: [tests/test_attention.py · flash backward 테스트](https://github.com/stanford-cs336/assignment2-systems/blob/ca8bc81a59b70516f7ebb2da4808daade877c736/tests/test_attention.py)
- 학습에 쓰는 법: 메모리 한계 학습에서 큰 중간값을 재계산으로 대체

### [state-spaces/mamba](../../analyses/state-spaces__mamba.md)

- 근거: [csrc/selective_scan/selective_scan_bwd_kernel.cuh · selective_scan_bwd_kernel](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/csrc/selective_scan/selective_scan_bwd_kernel.cuh), [csrc/selective_scan/reverse_scan.cuh · BlockReverseScan](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/csrc/selective_scan/reverse_scan.cuh)
- 학습에 쓰는 법: (B,L,D,N) 크기 상태 텐서를 저장하지 않아 메모리 N 배 절감

