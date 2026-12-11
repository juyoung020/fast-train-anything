# apple/coremltools 분석

## 개요
Core ML 변환·압축 도구(MIL 그래프 패스, optimize.torch/coreml). 실행 엔진은 비공개. 커밋 `a207b1a`.

## 기법
1. **상수 접기 패스** (`passes/defs/optimize_conv.py`, `optimize_linear.py`) — conv+BN/bias/scale, pad+conv, linear+add, matmul+add→linear. 변경이 없을 때까지 반복.
2. **민감도 가중 k-means(SqueezeLLM)** (`palettization/sensitive_k_means.py`) — 기울기 제곱 훅으로 Fisher 근사.
3. **DKM 학습 중 팔레트화 / 학습 후 팔레트화**.

## 출처
- https://github.com/apple/coremltools/blob/a207b1a3452eafe02f2d870f486287834af2c82d/coremltools/converters/mil/mil/passes/defs/optimize_conv.py
- https://github.com/apple/coremltools/blob/a207b1a3452eafe02f2d870f486287834af2c82d/coremltools/converters/mil/mil/passes/defs/optimize_linear.py
- https://github.com/apple/coremltools/blob/a207b1a3452eafe02f2d870f486287834af2c82d/coremltools/optimize/torch/palettization/sensitive_k_means.py
- https://github.com/apple/coremltools/blob/a207b1a3452eafe02f2d870f486287834af2c82d/coremltools/optimize/torch/palettization/_efficient_kmeans.py
