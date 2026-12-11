# hpcaitech/ColossalAI — Gemini 청크 메모리 관리자

## 개요
플러그인식 병렬 학습. 다른 프레임워크와 겹치지 않는 고유 기법은 Gemini(청크 + 메모리 통계 기반 GPU/CPU 배치)와 NEON CPU Adam.

## 기법
1. **청크 기반 이기종 배치** (`zero/gemini/placement_policy.py`, `chunk/chunk.py`): 워밍업 스텝에서 비모델 데이터 메모리 추적 → 정상 구간에서 `next_period_non_model_data_usage` 로 다음 구간 수요 예측 → 부족분만큼 다음 사용 시점이 가장 먼 청크부터 CPU로 축출. `max_prefetch` 개 청크는 비동기로 미리 GPU에.
2. **NEON Adam** (`extensions/csrc/kernel/arm/cpu_adam_arm.cpp`): float32x4 vfmaq/vsqrtq/vdivq, fp16 로드 변환, TILE+OpenMP.
3. ZeRO 플러그인들.

## 학습에 쓰는 법
GPU 메모리 초과 시 "다음 사용 시점 기준 축출 + 프리페치". ARM CPU 원소별 루프 템플릿.

## 출처
- https://github.com/hpcaitech/ColossalAI/blob/5c50b03a0f770adb0accb193d1e44ba3f82bd0b4/colossalai/zero/gemini/placement_policy.py
- https://github.com/hpcaitech/ColossalAI/blob/5c50b03a0f770adb0accb193d1e44ba3f82bd0b4/colossalai/zero/gemini/chunk/chunk.py
- https://github.com/hpcaitech/ColossalAI/blob/5c50b03a0f770adb0accb193d1e44ba3f82bd0b4/extensions/csrc/kernel/arm/cpu_adam_arm.cpp
