# qualcomm/ai-hub-models analysis

## Overview
A collection of models for Qualcomm AI Hub. Each model folder has model.py, app.py, perf.yaml, numerics.yaml and test.py. Commit `f590637`.

## Speed claims
| Claim | Source | Notes |
|---|---|---|
| YOLOv11-Det 4.428 ms, NPU 349/349 layers | src/qai_hub_models/models/yolov11_det/perf.yaml | Arduino VENTUNO Q, TFLite |
| COCO 46.1(float) → 37.2(w8a8) | numerics.yaml | Galaxy S25 |

## Techniques
1. **Embedded postprocessing graph** (`yolov11_det/model.py`, `templates/yolo/utils.py`): decode and argmax on the NPU, only NMS outside.
2. **Lite-MP mixed precision**: only 10% of layers in int16/fp16.
3. **Record accuracy and latency together**, and record tool versions and the number of NPU layers.

## Sources
- https://github.com/qualcomm/ai-hub-models/blob/f590637b947711f203b6eb99a0a417cd2c73ebe8/src/qai_hub_models/models/yolov11_det/model.py
- https://github.com/qualcomm/ai-hub-models/blob/f590637b947711f203b6eb99a0a417cd2c73ebe8/src/qai_hub_models/models/templates/yolo/utils.py
- https://github.com/qualcomm/ai-hub-models/blob/f590637b947711f203b6eb99a0a417cd2c73ebe8/src/qai_hub_models/models/yolov11_det/perf.yaml
- https://github.com/qualcomm/ai-hub-models/blob/f590637b947711f203b6eb99a0a417cd2c73ebe8/src/qai_hub_models/models/yolov11_det/numerics.yaml
