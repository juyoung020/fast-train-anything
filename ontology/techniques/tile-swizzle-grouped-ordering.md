# 프로그램 ID를 GROUP_SIZE_M 묶음으로 swizzle 해 L2 재사용 (`tile-swizzle-grouped-ordering`)

- 분류: `cache-blocking`
- 병목: `cache-miss`, `memory-bandwidth`
- 사용 저장소: 2개 · 씨앗 목록에 없는 새 기법

다른 이름: GEMM 프로그램 id를 GROUP_M 행 묶음 순서로 재배열해 L2 재사용 증가 / 프로그램 ID를 GROUP_SIZE_M 묶음으로 swizzle 해 L2 재사용

## 사례

### [microsoft/dion](../../analyses/microsoft__dion.md)

- 근거: [dion/newton_schulz_triton.py · _pid_to_block](https://github.com/microsoft/dion/blob/7692479288f928a3d61d1cc58137b4dbe4f71000/dion/newton_schulz_triton.py)
- 학습에 쓰는 법: Triton GEMM 계열 커널에서 같은 A 행 타일을 쓰는 블록들을 연달아 실행시켜 L2 적중률을 높인다.

```
pid_m, pid_n = tl.swizzle2d(pid_m, pid_n, num_pid_m, num_pid_n, GROUP_SIZE_M)
```

### [pytorch/pytorch](../../analyses/pytorch__pytorch.md)

- 근거: [torch/_inductor/kernel/templates/triton_mm.py.jinja · re-order program ID for better L2 performance](https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_inductor/kernel/templates/triton_mm.py.jinja)
- 학습에 쓰는 법: 큰 배치 정책·가치망 GEMM을 직접 Triton으로 짤 때 기본으로 넣는다
- 함정: tl.max_contiguous/tl.multiple_of 힌트는 스트라이드가 연속일 때만 붙임(틀리면 잘못된 벡터 로드)

```
width = GROUP_M * grid_n
group_id = pid // width
group_size = min(grid_m - group_id * GROUP_M, GROUP_M)
pid_m = group_id * GROUP_M + (pid % group_size)
pid_n = (pid % width) // (group_size)
```

