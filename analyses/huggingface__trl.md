# huggingface/trl — SFT·선호학습·온라인 RL 트레이너

## 개요
transformers Trainer 위의 SFT/DPO/KTO/Reward/GRPO/RLOO/증류 트레이너. 속도·메모리 요령은 docs/source/reducing_memory_usage.md·speeding_up_training.md 에 정리돼 있고, 최근엔 자체 Triton 커널(trl/kernels/)과 비동기 GRPO(트리 패킹)가 들어왔다.

## 속도 주장
저장소 수치 없음.

## 기법
### 데이터 형상
- **BFD 패킹**(bfd-sequence-packing): bfd(넘치면 버림)/bfd_split(잘라서 패킹, 토큰 보존)/wrapped(이어붙여 자르기, 연속성 깨져 성능 저하).
- **패딩 없는 배치**(varlen-packed-sequences): 샘플을 자르지 않고 평탄화, FA 가변 길이로 경계.
- **128 배수 패딩**(pad-to-multiple-bound-shapes): H100/B200 cuDNN SDPA 는 새 길이마다 호스트 메모리를 영구 보관 → 길이 종류를 묶는다. 생성 쪽은 TORCH_CUDNN_SDPA_DEPRIORITIZED=1.

### 메모리
- 활성 오프로드(saved_tensors_hooks + 스트림 겹치기), 선택적 체크포인트(어텐션 출력만 저장), expandable_segments 할당자, ZeRO-3 생성 시 가중치 모으기 끄기, vLLM 슬립 모드.

### 커널
- **fused-linear-cross-entropy** (trl/kernels/chunked_logprob.py): 4096 토큰 × 어휘 청크 타일로 투영하고 토큰당 프로그램이 (max, sum_exp, …) 온라인 통계를 누적. 엔트로피·log_sum_sq_probs·mean_logits·is_top1 은 constexpr 플래그. 핵심 교훈: 청크 곱을 bf16 으로 반올림 후 합치면 엔트로피가 계속 낮아지는 편향 → `torch.addmm(..., out_dtype=torch.float32)`.
- **selective_log_softmax**: 행 루프 logsumexp(fp32) / 행별 log_softmax(bf16).

### 온라인 RL 루프
- **generation-reuse**: `generate_every = steps_per_generation * num_iterations` — 생성 한 번을 누적 스텝·반복에 재사용.
- **TIS/MIS 보정**: vLLM 로그확률과 학습 로그확률 비를 [C_min, C_max] 로 절단(truncate) 또는 범위 밖 0(mask), 토큰/시퀀스 수준.
- **prefix-trie-packing** (AsyncGRPO `TreeRow`): 같은 프롬프트의 G 개 응답·다회 대화 분기를 트라이로 접음. 노드 키 = (토큰, 다음 토큰) 이라 노드마다 레이블 하나, 분기당 토큰 1개만 추가. 토큰 예산은 고유 토큰 기준. 트리 어텐션으로 각 세그먼트는 루트→자기 경로 K/V 만 봄. 공유가 없으면 그냥 패딩 없는 패킹.
- **비동기 롤아웃**: 자식 프로세스가 MPQueue 로 롤아웃 공급, RolloutGroup 에 model_version 기록.

## 반면교사
- bf16 청크 합산 편향(위). vLLM 서버 모드에서 같은 GPU 공유 금지.

## 출처
- https://github.com/huggingface/trl/blob/ac4d8de895a5435b3ca39c9a4850bf518d1d3eae/docs/source/reducing_memory_usage.md
- https://github.com/huggingface/trl/blob/ac4d8de895a5435b3ca39c9a4850bf518d1d3eae/docs/source/speeding_up_training.md
- https://github.com/huggingface/trl/blob/ac4d8de895a5435b3ca39c9a4850bf518d1d3eae/trl/kernels/chunked_logprob.py
- https://github.com/huggingface/trl/blob/ac4d8de895a5435b3ca39c9a4850bf518d1d3eae/trl/trainer/utils.py
- https://github.com/huggingface/trl/blob/ac4d8de895a5435b3ca39c9a4850bf518d1d3eae/trl/trainer/grpo_trainer.py
- https://github.com/huggingface/trl/blob/ac4d8de895a5435b3ca39c9a4850bf518d1d3eae/trl/trainer/async_grpo_trainer.py
