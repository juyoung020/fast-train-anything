# 프로그램 id를 GROUP_SIZE_M 묶음 순서로 재배치(tl.swizzle2d)해 같은 A 행 타일을 연속 블록이 공유, L2 적중률 향상 (`grouped-tile-swizzle-l2`)

- 분류: `cache-blocking`
- 병목: `cache-miss`, `memory-bandwidth`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [KellerJordan/modded-nanogpt](../../analyses/KellerJordan__modded-nanogpt.md)

- 근거: [track_1_short/perf/kernels/polar_express.py · _pid_to_block (tl.swizzle2d, GROUP_SIZE_M=8)](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/track_1_short/perf/kernels/polar_express.py)
- 학습에 쓰는 법: 직접 쓰는 Triton GEMM은 항상 그룹 순서 타일 매핑부터.

```
pid_m, pid_n = tl.swizzle2d(pid_m, pid_n, num_pid_m, num_pid_n, GROUP_SIZE_M)
```

