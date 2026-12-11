# alibaba/Pai-Megatron-Patch — PAI 의 Megatron 레시피

## 개요
Qwen·DeepSeek·Moonlight 등 모델별 Megatron-Core 학습 스크립트와 체크포인트 변환기. 자체 고속 커널은 거의 없고 설정 노출이 핵심(relevance partial).

## 기법
- 옵티마이저 offload 비율(0~1) — Megatron-LM-250328 은 패치 없으면 수렴 안 함(README 경고).
- 활성 체크포인트 sel/full/offload + 층 수.
- 이론 메모리 추정기(`toolkits/auto_configurator/report_theoretical_memory.py`): 가장 많이 실린 샤드 기준.
- ETP(전문가 TP) 분리: DeepSeek-V3 tp8-pp8-etp1-ep16.
- 분산 체크포인트 변환기(HF↔mcore torch_dist).

## 출처
- https://github.com/alibaba/Pai-Megatron-Patch/blob/a098ca5acbdeaf7172ce0393fa309b39a77506db/examples/deepseek_v3/README.md
- https://github.com/alibaba/Pai-Megatron-Patch/blob/a098ca5acbdeaf7172ce0393fa309b39a77506db/toolkits/auto_configurator/report_theoretical_memory.py
