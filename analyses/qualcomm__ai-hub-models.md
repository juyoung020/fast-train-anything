# qualcomm/ai-hub-models 분석

## 개요
Qualcomm AI Hub용 모델 모음. 모델 폴더마다 model.py·app.py·perf.yaml·numerics.yaml·test.py. 커밋 `f590637`.

## 속도 주장
| 주장 | 출처 | 비고 |
|---|---|---|
| YOLOv11-Det 4.428 ms, NPU 349/349 층 | src/qai_hub_models/models/yolov11_det/perf.yaml | Arduino VENTUNO Q, TFLite |
| COCO 46.1(float) → 37.2(w8a8) | numerics.yaml | Galaxy S25 |

## 기법
1. **후처리 그래프 내장** (`yolov11_det/model.py`, `templates/yolo/utils.py`) — 디코드·argmax를 NPU에서, NMS만 밖에서.
2. **Lite-MP 혼합 정밀** — 10% 층만 int16/fp16.
3. **정확도+지연 동시 기록**, 도구 버전·NPU 층 수 기록.

## 출처
- https://github.com/qualcomm/ai-hub-models/blob/f590637b947711f203b6eb99a0a417cd2c73ebe8/src/qai_hub_models/models/yolov11_det/model.py
- https://github.com/qualcomm/ai-hub-models/blob/f590637b947711f203b6eb99a0a417cd2c73ebe8/src/qai_hub_models/models/templates/yolo/utils.py
- https://github.com/qualcomm/ai-hub-models/blob/f590637b947711f203b6eb99a0a417cd2c73ebe8/src/qai_hub_models/models/yolov11_det/perf.yaml
- https://github.com/qualcomm/ai-hub-models/blob/f590637b947711f203b6eb99a0a417cd2c73ebe8/src/qai_hub_models/models/yolov11_det/numerics.yaml
