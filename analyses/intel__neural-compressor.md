# intel/neural-compressor

## 개요
Intel 모델 압축 도구. 가중치 전용 양자화(RTN·GPTQ·AWQ·TEQ·AutoRound), SmoothQuant, Gaudi FP8(측정→스케일→양자화), 가지치기·증류.

## 속도 주장
없음(기록할 만한 저장소 수치 없음).

## 기법
### 1. 2의 거듭제곱 FP8 스케일
스케일을 2^ceil(log2 s) 로 올림하거나 장치 고정 스케일(16^k 등)에 맞춤. 역양자화가 지수 조정이 되어 정확히 재현되고 빠름.

### 2. 저비트 정수 패킹
n비트 정수를 int32 등에 마스크·시프트·OR 로 묶음. 풀 때는 왼쪽 시프트 후 산술 오른쪽 시프트로 부호 확장.

## 학습에 쓰는 법
- FP8 학습 스케일을 2의 거듭제곱으로 두는 선택지(정밀도 최대 1비트 손해, 재현성·속도 이득).
- 패킹은 벡터화해 한 번에.

## 반면교사
- pack_tensor_with_torch 이중 루프 안 열마다 accelerator.synchronize() — 동기화가 시간을 지배.

## 출처
- https://github.com/intel/neural-compressor/blob/cc9be954feee38da6eb022eeff715755cf3dbe11/neural_compressor/torch/algorithms/fp8_quant/_core/scale_methods/round_scales_function.py
- https://github.com/intel/neural-compressor/blob/cc9be954feee38da6eb022eeff715755cf3dbe11/neural_compressor/torch/algorithms/weight_only/modules.py
