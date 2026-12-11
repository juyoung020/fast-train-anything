# 박스 xywh→xyxy 변환·클래스 최대값(argmax)·점수 곱을 모델 그래프 안에 넣어 가속기에서 실행, 출력 텐서를 작게 (`postprocess-in-graph`)

- 분류: `postprocessing-reduction`
- 병목: `pcie-transfer`, `postprocessing-cost`
- 사용 저장소: 2개

다른 이름: 검출 후처리(신뢰도 임계 필터·클래스 argmax)를 NPU의 PPU에서 수행, NMS만 호스트 CPU / 박스 xywh→xyxy 변환·클래스 최대값(argmax)·점수 곱을 모델 그래프 안에 넣어 가속기에서 실행, 출력 텐서를 작게

## 사례

### [DEEPX-AI/dx-compiler](../../analyses/DEEPX-AI__dx-compiler.md)

- 근거: [.deepx/toolsets/config-schema.md · ppu](https://github.com/DEEPX-AI/dx-compiler/blob/3213281dc77030eeaf4d9d12c058d303a1c7ac05/.deepx/toolsets/config-schema.md)
- 학습에 쓰는 법: NPU→호스트로 보내는 출력을 임계 통과 후보만으로 줄여 PCIe 전송·CPU 후처리 제거
- 함정: conf_thres 는 컴파일 시 고정 — 바꾸려면 재컴파일
- 함정: ppu 와 pre_optimize 는 동시 사용 불가

```
"ppu": { "type": 1, "conf_thres": 0.25, "num_classes": 80, "layer": {...} }
The PPU performs hardware-accelerated confidence filtering and class prediction (Argmax) on the NPU.
NMS is NOT supported by the PPU — it must run on the host CPU.
```

### [qualcomm/ai-hub-models](../../analyses/qualcomm__ai-hub-models.md)

- 근거: [src/qai_hub_models/models/yolov11_det/model.py · YoloV11Detector.forward (include_postprocessing)](https://github.com/qualcomm/ai-hub-models/blob/f590637b947711f203b6eb99a0a417cd2c73ebe8/src/qai_hub_models/models/yolov11_det/model.py), [src/qai_hub_models/models/templates/yolo/utils.py · detect_postprocess / get_most_likely_score](https://github.com/qualcomm/ai-hub-models/blob/f590637b947711f203b6eb99a0a417cd2c73ebe8/src/qai_hub_models/models/templates/yolo/utils.py)
- 학습에 쓰는 법: 비전 정책 관측 전처리·보상 계산의 축소 단계(argmax, 디코드)를 모델 그래프에 넣어 가속기→호스트 전송량을 줄인다
- 함정: NMS 는 그래프 밖(평가기 nms_iou_threshold=0.7) — 동적 개수 출력은 NPU에 부적합
- 함정: 양자화 시 점수 텐서 범위가 박스와 크게 달라 split_output 으로 분리해야 정확도 유지(추정)

```
boxes, scores = self.model(image)
if not self.include_postprocessing:
    if self.split_output: return boxes, scores
    return torch.cat([boxes, scores], dim=1)       # [B, 4+num_classes, N]
boxes, scores, classes = yolo_detect_postprocess(boxes, scores)   # [B,N,4],[B,N],[B,N]
```

