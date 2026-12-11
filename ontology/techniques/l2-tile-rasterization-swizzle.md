# GROUP_SIZE_M 묶음 프로그램 순서(그룹 래스터)로 L2 적중률 향상 (`l2-tile-rasterization-swizzle`)

- 분류: `cache-blocking`
- 병목: `cache-miss`, `memory-bandwidth`
- 사용 저장소: 2개 · 씨앗 목록에 없는 새 기법

다른 이름: CTA 순서를 2D 묶음(스위즐)으로 래스터해 L2 재사용 증가 / GROUP_SIZE_M 묶음 프로그램 순서(그룹 래스터)로 L2 적중률 향상

## 사례

### [NVIDIA/cutlass](../../analyses/NVIDIA__cutlass.md)

- 근거: [include/cutlass/gemm/threadblock/threadblock_swizzle.h · GemmIdentityThreadblockSwizzle](https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/include/cutlass/gemm/threadblock/threadblock_swizzle.h), [media/docs/cpp/efficient_gemm.md · Threadblock Rasterization](https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/media/docs/cpp/efficient_gemm.md)
- 학습에 쓰는 법: 대형 GEMM·어텐션에서 연속 실행되는 블록이 같은 입력 타일을 공유하도록 블록 번호→타일 매핑을 바꾼다
- 함정: 스위즐 폭은 문제 형상에 따라 튜닝 대상(log_swizzle_size)

### [triton-lang/triton](../../analyses/triton-lang__triton.md)

- 근거: [python/tutorials/03-matrix-multiplication.py · matmul_kernel (group_id, first_pid_m)](https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/python/tutorials/03-matrix-multiplication.py)
- 학습에 쓰는 법: Triton 으로 쓴 학습 GEMM·융합 커널에 그룹 래스터를 넣어 L2 재사용
- 함정: 마지막 그룹은 작을 수 있음(min 처리 필수)

```
num_pid_in_group = GROUP_SIZE_M * num_pid_n
group_id = pid // num_pid_in_group
first_pid_m = group_id * GROUP_SIZE_M
group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
pid_n = (pid % num_pid_in_group) // group_size_m
```

