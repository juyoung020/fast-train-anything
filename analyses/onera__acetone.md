# onera/acetone

commit `bc1c2c6063d7cd82c0c46147f15e9424ee846cb8` · LGPL-3.0 · Python→C · relevance: partial

## 개요
안전필수 임베디드용 신경망 C 코드 생성기(ECRTS'22). Keras·ONNX·NNet 모델을 파싱해 층별 mustache 템플릿으로 정적 C 코드·Makefile·테스트 데이터셋을 만든다. 목표는 예측 가능성(정적 메모리, WCET 분석).

## 속도 주장
없음(README는 의미 보존 실험만).

## 기법
1. **템플릿 C 생성 (template-dsl-backends)**: `generator/neural_network.py` 가 pystache로 `templates/layers/*/*.c.tpl` 렌더, 대상별 `templates/AVX512VNNI/`.
2. **합성곱 알고리즘 변형 (conv-algorithm-variants, 새 기법)**: `layers/convolution/README.md` "From the slowest to the fastest": 6loops → im2col+GEMM(nn/nt/tn/tt) → 채널 블록 직접 → 간접 GEMM, 3×3 Winograd F(2,2,3,3) HWC 블록 K 템플릿. "On AVX512, best output channel is 64 ... Shall be evaluated on target HW with smaller caches."
3. **패턴 융합 (kernel-fusion-pattern-rewrite, 새 기법)**: `pattern_matching/patterns/FuseConvBatchNorm.py` `alpha = scale/sqrt(var+eps)` 로 가중치·편향 접기, FuseActivationLayers, FuseMatMulAdd, FuseSigmoidMul. `optimization=True` 일 때만.
4. **생존 구간 버퍼 재사용 (liveness-buffer-reuse, 새 기법)**: `graph/graph_interpretor.py` `assign_liveliness_index` — 소비자가 모두 실행된 선행 출력의 인덱스를 반납·재사용, 버퍼 개수 = `max_path`.
5. **hex 부동소수 대조 (reference-parity-test)**: `cli/compare.py` `compare_floats(eps=128·DBL_EPSILON)`, `float.fromhex`.

## 학습에 쓰는 법
소형 정책망 배포·CPU 고속 추론용 코드 생성, BN 접기, 정적 버퍼 재사용, 포팅 검증의 hex 출력 대조.

## 출처
- https://github.com/onera/acetone/blob/bc1c2c6063d7cd82c0c46147f15e9424ee846cb8/src/acetone_nnet/graph/graph_interpretor.py
- https://github.com/onera/acetone/blob/bc1c2c6063d7cd82c0c46147f15e9424ee846cb8/src/acetone_nnet/generator/layers/convolution/README.md
- https://github.com/onera/acetone/blob/bc1c2c6063d7cd82c0c46147f15e9424ee846cb8/src/acetone_nnet/pattern_matching/patterns/FuseConvBatchNorm.py
- https://github.com/onera/acetone/blob/bc1c2c6063d7cd82c0c46147f15e9424ee846cb8/src/acetone_nnet/cli/compare.py
- https://github.com/onera/acetone/blob/bc1c2c6063d7cd82c0c46147f15e9424ee846cb8/src/acetone_nnet/templates/layers/Conv/template_Conv3x3_winograd.c.tpl
