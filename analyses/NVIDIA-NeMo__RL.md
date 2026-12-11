# NVIDIA-NeMo/RL — NeMo RL

## 개요
설계 문서(docs/design-docs/*)가 매우 구체적. RL 단계를 학습·생성·refit 으로 나눠 각각 tokens/s/GPU 를 재는 측정 체계가 특징.

## 속도 주장
DGX-H100 256장, DeepSeek V3 GRPO 온폴리시: 21.6 tokens/s/GPU, 스텝 75.6 s (performance-summary.md v0.8 표 한 행).

## 기법
- **shard-to-shard refit**: 기본 비코로케이트는 전체 텐서 브로드캐스트 → nccl_reshard 는 학습 샤드에서 생성 샤드로 필요한 바이트만. 양자화 소스는 논리 BF16 전송 후 수신측 FP8 양자화. NRL_REFIT_NUM_STREAMS=2 로 PP 단계별 리샤드 겹침.
- **PPO 스트리밍**: 완료 그룹 청크마다 value fwd → policy/ref fwd → GAE → policy bwd, 스텝은 마지막 1회. 정책 기울기는 GPU 상주, 파라미터·옵티마이저 상태만 오프로드. 청크별 어드밴티지 정규화 금지.
- **꼬리 인지 청크 선택**: 128 배치·최소 32 → 88+32+8 대신 88+40.
- **CP 부하 균형**: 시퀀스를 cp·2·tp 배수로 패딩, 앞·뒤 조각 짝짓기(인과 삼각형 균등).
- **정렬+스트라이드 동적 배치**: 청크 안 정렬 후 [i::shards] 분배, 마이크로배치는 그 안 최대 길이까지만 패딩.

## 측정
단계별 tokens/s/GPU, 스텝 시간 분해, MFU, 레시피 YAML 고정.

## 출처
- https://github.com/NVIDIA-NeMo/RL/blob/8f1d9b8179da91c51474bf3703279e8e7821e5eb/docs/about/performance-summary.md
- https://github.com/NVIDIA-NeMo/RL/blob/8f1d9b8179da91c51474bf3703279e8e7821e5eb/docs/design-docs/nccl-reshard-refit.md
- https://github.com/NVIDIA-NeMo/RL/blob/8f1d9b8179da91c51474bf3703279e8e7821e5eb/docs/design-docs/ppo-colocated-streaming.md
- https://github.com/NVIDIA-NeMo/RL/blob/8f1d9b8179da91c51474bf3703279e8e7821e5eb/docs/design-docs/sequence-packing-and-dynamic-batching.md
