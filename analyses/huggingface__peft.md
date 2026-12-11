# huggingface/peft — 파라미터 효율 파인튜닝 표준

## 개요
LoRA 를 중심으로 50여 종 PEFT 방법(src/peft/tuners/*)을 제공. 기반 층을 감싸 어댑터 출력만 더하는 구조라 **기울기·옵티마이저 상태 메모리**를 없애지만, 커널 융합은 하지 않는다(그건 unsloth·Liger 몫). 양자화 기반층(bnb, GPTQ, AWQ, HQQ, torchao, TransformerEngine)별 LoRA 래퍼가 있다.

## 속도 주장
저장소 차원 수치 없음. method_comparison 스위트에 길이 버킷팅 25% 단축, 긴 생성이 검증 시간 3배 이상 같은 실측 메모.

## 기법
### LoRA (lora-low-rank-adapter)
`Linear.forward`: `result = result + lora_B(lora_A(dropout(x))) * scaling`. 입력을 어댑터 dtype(보통 fp32) 으로 캐스팅해 양자화 기반의 품질 손실을 어댑터가 일부 메움. bnb 래퍼는 autocast 가 꺼져 있으면 결과 dtype 으로 되돌리는 `requires_conversion` 처리.

### rsLoRA (rslora-rank-stable-scaling)
scaling = alpha/sqrt(r). alpha/r 은 랭크를 키우면 업데이트가 작아져 학습률을 다시 맞춰야 함.

### DoRA (dora-detached-norm-cache)
`result_dora = (m/||W+sBA|| - 1) * base_result + m/||·|| * lora(x) * s`. 노름은 `.detach()` (논문 4.3절) 하고 `cache_decorator` 로 추론 중 재사용. FSDP 호환을 위해 `lora_B(lora_A(eye))` 로 가중치 곱을 구함. base_result 를 재사용해 기반 matmul 을 두 번 하지 않음.

### 혼합 어댑터 배치 (mixed-adapter-batch)
`_mixed_batch_forward`: 기반층 1회 + 고유 어댑터별 하위 배치. 여러 정책을 하나의 기반에서 동시에 돌릴 때 유용.

### 병합 (merge-adapter-for-inference)
`get_delta_weight` = B@A*scale, CPU 에선 bf16 matmul 이 느려 fp32 로 올려 계산. safe_merge 는 복사본에 병합 후 NaN 검사.

### 길이 버킷팅 / 평가 생성 상한
MetaMathQA 비교 스위트: 배치의 20배 버킷 안에서만 정렬 → 배치 4·버킷 80 에서 학습 시간 25% 단축. 평가는 max_length 와 max_new_tokens 중 작은 값 — 몇 개의 긴 생성이 검증 시간을 3배 이상 늘림.

## 검증·측정
비교 스위트는 시드·설정 버전 관리, 결과 JSON 에 accelerator_memory_max·reserved_99th·train_time 기록. 메모리 비교는 최대·99분위로.

## 반면교사
"PEFT = 메모리 효율" 착각: 활성 메모리는 그대로. 긴 시퀀스는 체크포인트·청크 손실 필요(memory_efficient_training.md).

## 출처
- https://github.com/huggingface/peft/blob/4461435226634ddd12b788d5a28cad6cb0f9c412/src/peft/tuners/lora/layer.py
- https://github.com/huggingface/peft/blob/4461435226634ddd12b788d5a28cad6cb0f9c412/src/peft/tuners/lora/dora.py
- https://github.com/huggingface/peft/blob/4461435226634ddd12b788d5a28cad6cb0f9c412/src/peft/tuners/lora/bnb.py
- https://github.com/huggingface/peft/blob/4461435226634ddd12b788d5a28cad6cb0f9c412/method_comparison/MetaMathQA/README.md
- https://github.com/huggingface/peft/blob/4461435226634ddd12b788d5a28cad6cb0f9c412/docs/source/developer_guides/memory_efficient_training.md
