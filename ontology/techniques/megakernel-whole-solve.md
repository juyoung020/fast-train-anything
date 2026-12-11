# linesearch 의 jv·quad·qacc/Ma/Jaref 갱신 융합 + 3개 alpha 동시 평가 + 지연 로드 (`megakernel-whole-solve`)

- 분류: `kernel-structure`
- 병목: `launch-overhead`, `memory-roundtrip`, `register-pressure`
- 사용 저장소: 1개

## 사례

### [google-deepmind/mujoco_warp](../../analyses/google-deepmind__mujoco_warp.md)

- 근거: [mujoco_warp/_src/solver.py · 설계 주석(약 1080행) / _compute_efc_eval_pt_3alphas](https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/mujoco_warp/_src/solver.py)
- 학습에 쓰는 법: 라인서치·반복 솔버는 후보 여러 개를 한 번에 평가하고 분기·로드를 한 번만.
- 함정: (block_dim, ls_iterations, cone_type, fuse_jv) 조합마다 별도 컴파일
- 함정: shared memory 캐시는 효과 없었음(실패 기록)

```
# 5. BATCHED 3-ALPHA EVALUATION - ... Performs constraint type branching once per row
# 6. DEFERRED DATA LOADING - efc_D and efc_frictionloss are only loaded
#    inside the constraint branches where they're needed, reducing register pressure
# Optimizations attempted but not beneficial:
# - Caching EFC data (Jaref, jv, quad, etc.) in shared memory tiles
```

