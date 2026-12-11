# hiyouga/LlamaFactory — 통합 파인튜닝 프레임워크

## 개요
기법 대부분은 외부 라이브러리 통합(unsloth, Liger, GaLore, APOLLO, BAdam, vLLM). 직접 구현된 것은 데이터 패킹·체크포인트 오프로드·LoRA+ 옵티마이저 정도라 relevance partial.

## 속도 주장
unsloth 장문 학습 FA2 대비 117% 속도·50% 메모리(Llama-2-7B-56k, 24GB), unsloth LoRA 170% (README 뉴스 항목).

## 기법
- **greedy-knapsack-packing-bisect**: 전처리에서 길이 정렬 → bisect 로 남은 용량에 맞는 최대 샘플 선택 반복. 오프라인 1회.
- **neat-packing-segment-ids**: attention_mask 에 샘플 번호를 넣고 get_unpad_data 가 indices/cu_seqlens/max_seqlen 생성(FA varlen). 단 .item() 동기화.
- **체크포인트 CPU 오프로드**: unsloth 2024-07 판 이식, non_blocking 만 사용.
- **LoRA+**: B 행렬에 lr_ratio 배 학습률.

## 반면교사
패킹 경계 계산의 .item().

## 출처
- https://github.com/hiyouga/LlamaFactory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/data/processor/processor_utils.py
- https://github.com/hiyouga/LlamaFactory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/model/model_utils/packing.py
- https://github.com/hiyouga/LlamaFactory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/model/model_utils/checkpointing.py
- https://github.com/hiyouga/LlamaFactory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/train/trainer_utils.py
- https://github.com/hiyouga/LlamaFactory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/README.md
