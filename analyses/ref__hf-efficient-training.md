# 참고 문서: Hugging Face — Methods and tools for efficient training on a single GPU

출처: https://huggingface.co/docs/transformers/main/en/perf_train_gpu_one (마크다운: …/perf_train_gpu_one.md)

## 요점
- 배치 크기: 2의 거듭제곱. fp16은 8의 배수, A100은 64의 배수(타일·웨이브 양자화).
- 기울기 누적: 1×64보다 4×16이 낫다(누적 단계가 많을수록 느림). 기울기 체크포인팅은 메모리를 크게 줄이는 대신 약 20 % 느리다.
- 정밀도: fp16은 가중치 사본이 2개(fp32 마스터)이고, bf16은 손실 스케일이 필요 없다. tf32는 Ampere 이상에서 행렬곱 처리량이 최대 "16x"(문서 표현).
- 옵티마이저: adamw_apex_fused / adamw_torch_fused, 8비트 Adam, Adafactor(상태 메모리 절감).
- 데이터: pinned memory + num_workers 4. `empty_cache` 를 자주 부르면 약 10 % 느리다.
- torch.compile 백엔드 표, SDPA → fp16/bf16에서 FlashAttention-2, Liger 커널(융합 손실·RMSNorm).

## 연결된 기법
- bf16-autocast-no-scaler, selective-activation-checkpoint 관련 → stanford-cs336__assignment2-systems.yaml
