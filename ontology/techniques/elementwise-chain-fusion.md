# 배열 연산 사슬을 하나의 GPU 셰이더(WGSL)로 융합, 리덕션·matmul 경계에서 끊기 (`elementwise-chain-fusion`)

- 분류: `kernel-fusion`
- 병목: `launch-overhead`, `memory-bandwidth`, `memory-roundtrip`
- 사용 저장소: 3개

다른 이름: RMSNorm+RoPE+[B,S,HD]→[B,H,S,D] 전치를 한 Pallas 커널로(HBM 3패스→1~2패스), exact 모드는 0 ULP / torch.compile이 만든 Triton 코드를 읽고 add+mul+활성화를 하나의 커널로 융합 / 배열 연산 사슬을 하나의 GPU 셰이더(WGSL)로 융합, 리덕션·matmul 경계에서 끊기

## 사례

### [AI-Hypercomputer/maxdiffusion](../../analyses/AI-Hypercomputer__maxdiffusion.md)

- 근거: [src/maxdiffusion/kernels/fused_rmsnorm_rope_pallas.py · norm_mode exact/fused, rope_accum](https://github.com/AI-Hypercomputer/maxdiffusion/blob/b77ecf7db673a09846ea05dbfe033bfb412e6f64/src/maxdiffusion/kernels/fused_rmsnorm_rope_pallas.py)
- 효과: claim: 전치 relayout 0.35 ms x 4 ops/2 steps, 40스텝 디노이즈당 약 1.75 s 제거 대상; source: src/maxdiffusion/kernels/fused_rmsnorm_rope_pallas.py; conditions: 16 cores, 18,900 tokens x 5120 bf16
- 학습에 쓰는 법: 정규화+위치인코딩+레이아웃 변환이 붙은 구간을 하나로
- 함정: fused 모드는 리덕션 트리 차이로 bf16 반올림 뒤집힘(~0.001% 원소)
- 함정: 짝 교환은 strided gather 대신 lane rotate 2번+select (Mosaic 제약)

### [gpu-mode/lectures](../../analyses/gpu-mode__lectures.md)

- 근거: [lecture_018/kernels/triton_fused_add_mul_activation.py · fused add-mul-activation](https://github.com/gpu-mode/lectures/blob/09a09b68a691f979e1add2d5b0c6955b245bef42/lecture_018/kernels/triton_fused_add_mul_activation.py), [lecture_018/torch_compile_generated_triton.py · inductor 생성 코드](https://github.com/gpu-mode/lectures/blob/09a09b68a691f979e1add2d5b0c6955b245bef42/lecture_018/torch_compile_generated_triton.py), [https://horace.io/brrr_intro.html · operator fusion — x.cos().cos() 전역 읽기·쓰기 4 → 2](https://github.com/gpu-mode/lectures/blob/09a09b68a691f979e1add2d5b0c6955b245bef42/https://horace.io/brrr_intro.html)
- 학습에 쓰는 법: 관측 정규화·보상 계산 같은 원소별 연산 사슬을 한 커널로
- 함정: TORCH_LOGS로 융합 결과 확인 후 수동 커널 여부 결정

### [runmat-org/runmat](../../analyses/runmat-org__runmat.md)

- 근거: [crates/runmat-accelerate/src/fusion.rs · active_fusion, FusionKind](https://github.com/runmat-org/runmat/blob/6bd84db710142e9ed7d4a486fd7635925bc5d67f/crates/runmat-accelerate/src/fusion.rs), [crates/runmat-accelerate/src/fusion/wgsl_source.rs · (WGSL 생성)](https://github.com/runmat-org/runmat/blob/6bd84db710142e9ed7d4a486fd7635925bc5d67f/crates/runmat-accelerate/src/fusion/wgsl_source.rs), [crates/runmat-accelerate/src/fusion/matmul_boundary.rs · (matmul 경계)](https://github.com/runmat-org/runmat/blob/6bd84db710142e9ed7d4a486fd7635925bc5d67f/crates/runmat-accelerate/src/fusion/matmul_boundary.rs)
- 학습에 쓰는 법: 보상·관측 후처리의 원소별 연산 사슬을 한 커널로 묶어 중간 배열 왕복 제거
- 함정: 융합 허용(admission) 판정 비용 자체를 따로 관측해 커널 시간과 섞지 않음(admission.rs 주석)

