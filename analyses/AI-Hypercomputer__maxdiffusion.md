# AI-Hypercomputer/maxdiffusion
## 기법
- **실행 파일 직렬화 캐시** (https://github.com/AI-Hypercomputer/maxdiffusion/blob/b77ecf7db673a09846ea05dbfe033bfb412e6f64/src/maxdiffusion/aot_cache.py): 영속 컴파일 캐시도 추적·lowering·해시 비용이 매 기동 수 초 → 실행 파일 자체를 저장. 시그니처 = 배열 형상/dtype+treedef+static 값, 파이썬 스칼라는 타입만 키(가이던스 3.0/4.0 공유).
- **융합 RMSNorm+RoPE+전치 커널** (https://github.com/AI-Hypercomputer/maxdiffusion/blob/b77ecf7db673a09846ea05dbfe033bfb412e6f64/src/maxdiffusion/kernels/fused_rmsnorm_rope_pallas.py): 전치는 (8,128) 타일 때문에 bitcast 가 아닌 물리 relayout. exact 모드 0 ULP, fused 모드는 1패스.
- **XLA TPU 플래그 묶음**: async collective fusion, LHS rerun 등 (README).
- **latent 캐시**: tfrecord.
## 반면교사
첫 스텝 137~142 s vs 정상 36 s: 컴파일 시간 분리 측정 필요.
