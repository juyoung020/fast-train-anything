# deepseek-ai/DeepSeek-V3.2-Exp — DeepSeek Sparse Attention
- **라이트닝 인덱서(dsa-lightning-indexer-topk)**: q·k 를 하다마드 회전(`rotate_activation`) 후 FP8 양자화, k 는 FP8 캐시+스케일 캐시. TileLang `fp8_index_kernel`: 블록(512)을 128씩 2단 파이프라인으로 k 를 공유메모리에 올려 GEMM → ReLU × 헤드 가중치(q_s) → 헤드 합 × k_s. 쿼리마다 `topk(2048)` 를 마스크(-inf scatter)로 MLA 에 적용.
- **2의 거듭제곱 스케일 비트 트릭(power-of-two-scale-bit-trick)**: `fast_log2_ceil`(지수 비트 + 가수≠0), `fast_pow2`((x+127)<<23).
- 논문(arXiv 2512.02556): 밀집 워밍업(인덱서만, lr 1e-3, 1,000 스텝, 2.1B 토큰, KL 로 어텐션 분포 정렬) → 희소 학습(lr 7.3e-6, 15,000 스텝, 943.7B 토큰). 코어 어텐션 O(L²)→O(Lk). 요약 [ref__deepseek-v32-dsa](ref__deepseek-v32-dsa.md).
- 벤치: V3.1-Terminus 와 동등(MMLU-Pro 85.0/85.0, AIME 2025 88.4→89.3).
출처: https://github.com/deepseek-ai/DeepSeek-V3.2-Exp/blob/87e509a2e5a100d221c97df52c6e8be7835f0057/inference/kernel.py , https://github.com/deepseek-ai/DeepSeek-V3.2-Exp/blob/87e509a2e5a100d221c97df52c6e8be7835f0057/inference/model.py
