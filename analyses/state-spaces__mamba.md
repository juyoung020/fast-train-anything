# state-spaces/mamba 분석

## 개요
Mamba(선택적 SSM) 와 Mamba-2(SSD) 공식 구현. 시뮬·RL 관점에서 가장 쓸모 있는 부분은 **선형 순환을 병렬 스캔으로 바꾸는 하드웨어 친화 커널**. 읽은 커밋 `e9594ce`.

## 기법
1. **결합 연산 스캔** (`selective_scan_common.h::SSMScanOp`) — `(a0,b0)∘(a1,b1) = (a1·a0, a1·b0 + b1)`. a = exp2(Δ·A·log2e), b = Δ·B·u. `cub::BlockScan<..., BLOCK_SCAN_WARP_SCANS>`.
2. **청크 접두 이월** — 청크 = 스레드 수 × 항목 수, 청크 끝 접두를 `smem_running_prefix` 로 넘김. 상태 h 는 HBM 에 안 씀.
3. **역전파 재계산** — `reverse_scan.cuh` 역방향 블록 스캔.
4. **로드** — WARP_TRANSPOSE, 짝수 길이면 벡터 직접 IO.
5. **BOOL_SWITCH** — 런타임 플래그를 템플릿으로.
6. **Mamba-2 SSD** (`ops/triton/ssd_*.py`) — 청크 내 행렬곱 + 청크 간 상태 전달 5단 분해.

## 검증
`tests/ops/test_selective_scan.py`: 순차 참조와 비교.

## 학습에 쓰는 법
GAE(δ_t + γλ·A_{t+1}) 와 할인 리턴, 선형 시스템 롤아웃은 (a,b) 스캔 그대로. 긴 에피소드는 청크 + 접두 이월로 상태를 레지스터/smem 에만.

## 출처
- https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/csrc/selective_scan/selective_scan_fwd_kernel.cuh
- https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/csrc/selective_scan/selective_scan_common.h
- https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/csrc/selective_scan/reverse_scan.cuh
- https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/mamba_ssm/ops/triton/ssd_combined.py
