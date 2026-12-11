# airockchip/rknn-toolkit2 분석

## 개요
Rockchip NPU 변환·양자화 도구. 핵심은 바이너리 휠, 공개는 예제·문서. 커밋 `2c72317`.

## 기법
1. **정규화를 모델에** — `rknn.config(mean_values, std_values, quant_img_RGB2BGR)` 로 NPU가 uint8 원본 입력.
2. **2단계 혼합 양자화** — step1이 층별 entire/single 코사인·유클리드 오차와 cfg 생성, 사용자가 층 지정, step2 빌드.
3. **AutoSparsity** — 학습 루프에 한 줄.

## 반면교사
- 소스 비공개라 검증 불가.

## 출처
- https://github.com/airockchip/rknn-toolkit2/blob/2c723177a94fac65cbc036d722907ddbc91980cf/rknn-toolkit2/examples/functions/hybrid_quant/step1.py
- https://github.com/airockchip/rknn-toolkit2/blob/2c723177a94fac65cbc036d722907ddbc91980cf/rknn-toolkit2/examples/functions/hybrid_quant/README.md
- https://github.com/airockchip/rknn-toolkit2/blob/2c723177a94fac65cbc036d722907ddbc91980cf/rknn-toolkit2/examples/functions/multi_batch/test.py
- https://github.com/airockchip/rknn-toolkit2/blob/2c723177a94fac65cbc036d722907ddbc91980cf/autosparsity/README.md
