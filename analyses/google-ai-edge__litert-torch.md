# google-ai-edge/litert-torch 분석

## 개요
PyTorch → LiteRT 변환기, 생성형 모델(HF) 내보내기 경로(export_hf). 커밋 `fa6b3d3`.

## 기법
1. **고정 KV 캐시 + dynamic_update_slice** (`export_hf/core/cache.py`). K 시퀀스 축이 (S,H)/(H,S) 둘 다 가능(`k_ts_idx`), GPU는 composite 연산으로.
2. **병렬 투영 융합** (`fused_linear.py`) — qkv, gate/up.
3. **연산자별 양자화 레시피** (`quantization.py`).

## 출처
- https://github.com/google-ai-edge/litert-torch/blob/fa6b3d3f4f342a3fa0d1accf4f3ced47e47adbfe/litert_torch/generative/export_hf/core/cache.py
- https://github.com/google-ai-edge/litert-torch/blob/fa6b3d3f4f342a3fa0d1accf4f3ced47e47adbfe/litert_torch/generative/export_hf/core/fused_linear.py
- https://github.com/google-ai-edge/litert-torch/blob/fa6b3d3f4f342a3fa0d1accf4f3ced47e47adbfe/litert_torch/generative/export_hf/core/quantization.py
