# 템플릿 이미지를 한 번 인코딩해 물체 모델을 만들고 이후 질의마다 디코더만 실행 (`encode-once-decode-many`)

- 분류: `model-reduction`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [DLR-RM/NeMO](../../analyses/DLR-RM__NeMO.md)

- 근거: [src/nemolib/model.py · encode_images / decode_images / _generate_neural_object_model (torch.no_grad)](https://github.com/DLR-RM/NeMO/blob/76478815baf2c99002cccbee98426773fa4e59cd/src/nemolib/model.py)
- 학습에 쓰는 법: 고정 조건(지도·물체·목표)을 한 번 임베딩해 캐시하고 매 스텝은 가벼운 디코더만 돌린다.

