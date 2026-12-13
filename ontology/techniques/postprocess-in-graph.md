# Put box xywh->xyxy conversion, class argmax and score multiply inside the model graph to run on the accelerator with smaller outputs (`postprocess-in-graph`)

- Category: `postprocessing-reduction`
- Bottleneck: `pcie-transfer`, `postprocessing-cost`
- Repositories: 2

Also known as: Put box xywh->xyxy conversion, class max (argmax) and score multiplication inside the model graph to run on the accelerator, making the output tensors small / Run detection postprocessing (confidence threshold filter, class argmax) on the NPU's PPU; only NMS on host CPU

## Cases

### [DEEPX-AI/dx-compiler](../../analyses/DEEPX-AI__dx-compiler.md)

- Evidence: [.deepx/toolsets/config-schema.md · ppu](https://github.com/DEEPX-AI/dx-compiler/blob/3213281dc77030eeaf4d9d12c058d303a1c7ac05/.deepx/toolsets/config-schema.md)
- Use in training: Shrink NPU->host output to only above-threshold candidates, removing PCIe transfer and CPU postprocessing
- Pitfalls: conf_thres is fixed at compile time - recompile to change
- Pitfalls: ppu and pre_optimize cannot be used together

```
"ppu": { "type": 1, "conf_thres": 0.25, "num_classes": 80, "layer": {...} }
The PPU performs hardware-accelerated confidence filtering and class prediction (Argmax) on the NPU.
NMS is NOT supported by the PPU — it must run on the host CPU.
```

### [qualcomm/ai-hub-models](../../analyses/qualcomm__ai-hub-models.md)

- Evidence: [src/qai_hub_models/models/yolov11_det/model.py · YoloV11Detector.forward (include_postprocessing)](https://github.com/qualcomm/ai-hub-models/blob/f590637b947711f203b6eb99a0a417cd2c73ebe8/src/qai_hub_models/models/yolov11_det/model.py), [src/qai_hub_models/models/templates/yolo/utils.py · detect_postprocess / get_most_likely_score](https://github.com/qualcomm/ai-hub-models/blob/f590637b947711f203b6eb99a0a417cd2c73ebe8/src/qai_hub_models/models/templates/yolo/utils.py)
- Use in training: Put the reducing steps (argmax, decode) of vision-policy observation preprocessing and reward computation into the model graph to cut accelerator-to-host transfer
- Pitfalls: NMS is outside the graph (evaluator nms_iou_threshold=0.7) - dynamic-count output is unsuited to the NPU
- Pitfalls: When quantizing, the score tensor range differs greatly from the boxes so they must be separated with split_output to keep accuracy (inferred)

```
boxes, scores = self.model(image)
if not self.include_postprocessing:
    if self.split_output: return boxes, scores
    return torch.cat([boxes, scores], dim=1)       # [B, 4+num_classes, N]
boxes, scores, classes = yolo_detect_postprocess(boxes, scores)   # [B,N,4],[B,N],[B,N]
```

