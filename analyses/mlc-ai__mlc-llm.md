# mlc-ai/mlc-llm — 컴파일러 기반 범용 LLM 배포

## 개요
모델을 TVM Relax 그래프로 만들고 `compiler_pass/pipeline.py` 의 단계별 패스로 하강: (1) 그래프 융합·디스패치(Triton·cuBLAS·FT 역양자화 에필로그·add+RMSNorm), (2) TIR 하강(LegalizeOps·FuseOps·FuseTIR), (3) TIR 융합(역양자화+matmul+원소별, 역양자화+take), (4) dlight 기본 스케줄 + LowBatchGemvSpecialize, (5) VM 하강(정적 메모리 계획, CUDA Graph 재작성, IPC all-reduce 재작성, KillAfterLastUse).

## 기법
- **역양자화 융합**: FuseDequantizeMatmulEwise 등 — fp16 가중치를 HBM 에 다시 쓰지 않음.
- **배치 범위별 스케줄**: 배치 ≤2 → LowBatchGEMV(2), ≤8 → (4), 그 외 Matmul. 스레드 불변 If 로 한 커널에 넣음.
- **정적 메모리 계획 + CUDA Graph**: StaticPlanBlockMemory → RewriteCUDAGraph → AttachCUDAGraphAllocInitFunc.
- **2단 softmax**: 어휘 청크별 (sum, max) 후 정규화.
- **jump-forward**: 문법이 정한 문자열을 디코드 없이 커밋, MAX_ROLLBACK_TOKENS 내 재토큰화.

## 학습에 쓰는 법
- 형태가 거의 고정된 정책 추론은 컴파일러 정적 메모리 계획 + 그래프로. 작은 배치 전용 스케줄을 따로.

## 출처
- https://github.com/mlc-ai/mlc-llm/blob/ca6274826acda36fc87c9f40218a8819318ff6bb/python/mlc_llm/compiler_pass/pipeline.py
- https://github.com/mlc-ai/mlc-llm/blob/ca6274826acda36fc87c9f40218a8819318ff6bb/python/mlc_llm/compiler_pass/low_batch_specialization.py
- https://github.com/mlc-ai/mlc-llm/blob/ca6274826acda36fc87c9f40218a8819318ff6bb/python/mlc_llm/compiler_pass/fuse_dequantize_matmul_ewise.py
- https://github.com/mlc-ai/mlc-llm/blob/ca6274826acda36fc87c9f40218a8819318ff6bb/python/mlc_llm/compiler_pass/attach_softmax_with_temperature.py
- https://github.com/mlc-ai/mlc-llm/blob/ca6274826acda36fc87c9f40218a8819318ff6bb/cpp/serve/engine_actions/batch_jumpforward.cc
