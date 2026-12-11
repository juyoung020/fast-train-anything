# axolotl-ai-cloud/axolotl — 설정 기반 파인튜닝 통합 프레임워크

## 개요
여러 가속 기법(멀티팩, LoRA 융합, CCE, Liger, 전문가 커널, CP/ALST, QAT/NVFP4)을 YAML 플래그로 묶음. 고유한 것은 MoE 커널 autotune 운영(이웃 탐색·디스크 캐시).

## 기법
- **LoRA 융합**: unsloth 영감, 어텐션 코드 문자열을 apply_qkv/apply_o 로 치환, DDP·DeepSpeed·FSDP2 지원.
- **멀티팩**: cu_seqlens 로 FA 에 경계 전달, FA 없으면 4D 마스크(효율 낮음).
- **autotune-neighborhood-search**: 크기 버킷(M_BUCKET 등)만 다른 키는 가장 가까운 승자 주변(거리 1–2) 후보만 측정. NVFP4 는 전체 100+ 후보.
- **autotune-dispatch-cache-file**: 승자를 파일에 저장, 체크포인트마다 랭크 합집합으로 갱신 — EP 에서 랭크별 벤치마크 시점 차이가 DeepEP combine 장벽 스트래글러가 되는 문제 해결.
- **ScatterMoE/SonicMoE**: experts_implementation 레지스트리에 등록, 라우팅은 모델 쪽 유지.
- **FP32 LoRA 기울기**: BF16 GEMM 입력 + FP32 출력, 어댑터만 FP32.

## 반면교사
프로세스 내 autotune 캐시만 쓰는 분산 학습.

## 출처
- https://github.com/axolotl-ai-cloud/axolotl/blob/7ac782c813ce9c17f1e30ed8bf9a4864ebbf1ee7/docs/lora_optims.qmd
- https://github.com/axolotl-ai-cloud/axolotl/blob/7ac782c813ce9c17f1e30ed8bf9a4864ebbf1ee7/docs/multipack.qmd
- https://github.com/axolotl-ai-cloud/axolotl/blob/7ac782c813ce9c17f1e30ed8bf9a4864ebbf1ee7/docs/optimizations.qmd
- https://github.com/axolotl-ai-cloud/axolotl/blob/7ac782c813ce9c17f1e30ed8bf9a4864ebbf1ee7/src/axolotl/integrations/kernels/README.md
- https://github.com/axolotl-ai-cloud/axolotl/blob/7ac782c813ce9c17f1e30ed8bf9a4864ebbf1ee7/src/axolotl/integrations/kernels/autotune_neighborhood.py
