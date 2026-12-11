# DLR-RM/NeMO 분석

- 커밋 76478815baf2c99002cccbee98426773fa4e59cd / 별 45 / MIT / relevance: none
- "Finding NeMO" 퓨샷 인식: 템플릿 뷰 → 인코더(DPT·교차주의) → 신경 물체 모델 → 디코더로 2D-3D 대응 → PnP.
- 학습 고속화 무관. 참고: 한 번 인코딩·여러 번 디코딩(`src/nemolib/model.py` `encode_images`/`decode_images`), 반면교사로 배치 루프 PnP-RANSAC(100,000 반복).
- 출처: https://github.com/DLR-RM/NeMO/blob/76478815baf2c99002cccbee98426773fa4e59cd/src/nemolib/model.py
