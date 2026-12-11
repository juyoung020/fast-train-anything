# deepseek-ai/DeepSeek-V3 (추론 데모 + 보고서)
보고서 요약은 [ref__deepseek-v3-report](ref__deepseek-v3-report.md).
## 코드 기법
- **FP8 블록 양자화(Triton)** `inference/kernel.py`: `act_quant_kernel` 은 128 원소마다 amax/448 스케일(ue8m0 옵션이면 2^ceil(log2)), `fp8_gemm_kernel` 은 BLOCK_K=128 루프마다 `tl.dot(a,b)*a_s*b_s` 를 FP32 누적 — 블록마다 스케일을 곱하므로 K 축 스케일이 달라도 정확. 오토튠 BLOCK_M 16~64, N 32~128, stages 3~6, num_warps 8.
- **MLA 흡수(mla-weight-absorption)**: `attn_impl='absorb'` 는 kv_cache(kv_lora_rank)와 pe_cache(rope 차원)만 저장, q_nope 에 wkv_b 앞부분을 곱해 잠재 공간 점수, 출력에 뒷부분을 곱함.
- **그룹 제한 라우팅(node-limited-group-routing)** + **편향 균형(aux-loss-free-bias-balancing)**: `Gate.forward` — 편향은 선택에만, 가중치는 원 점수.
## 반면교사
데모 `MoE.forward` 는 `bincount().tolist()` 로 호스트 동기화 + 전문가 파이썬 루프.
출처: https://github.com/deepseek-ai/DeepSeek-V3/blob/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/inference/kernel.py , https://github.com/deepseek-ai/DeepSeek-V3/blob/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/inference/model.py
