# Xilinx/brevitas

## 개요
조립형 양자화 연구 라이브러리. 스케일·영점·반올림·클램프를 TorchScript 모듈로 갈아 끼워 임의 비트폭·minifloat 를 실험. QAT·PTQ(GPTQ/GPFQ, AdaRound, 등화, 회전) 지원, FINN/ONNX 내보내기. 속도 커널은 없음.

## 속도 주장
없음(정확도 연구용).

## 기법
### 1. 학습 반올림(AdaRound)
floor(x)+p, p 는 늘린 시그모이드를 0~1 로 클램프. 평가 때 p>0.5 로 굳힘.

### 2. 통계로 초기화한 학습 스케일
QAT 처음 N 스텝은 활성 통계를 모멘텀 평균으로 버퍼에 모은 뒤 학습 파라미터로 제자리 복사.

### 3. 지연 양자화
quant_delay_steps 동안 원본 통과, 그 뒤 양자화값 사용.

## 학습에 쓰는 법
- 정책망 QAT 일정: 부동소수로 먼저 수렴 → 통계로 스케일 초기화 → 학습 스케일.
- 배포 전 반올림만 짧게 학습해 저비트 정확도 회복.

## 반면교사
- 파이썬 정수 카운터 분기는 컴파일 그래프에서 재컴파일 원인(추정).

## 출처
- https://github.com/Xilinx/brevitas/blob/47d3b31ccdc23d6e0af8c6ddb31efd3abb5b9344/src/brevitas/core/function_wrapper/learned_round.py
- https://github.com/Xilinx/brevitas/blob/47d3b31ccdc23d6e0af8c6ddb31efd3abb5b9344/src/brevitas/core/scaling/standalone.py
- https://github.com/Xilinx/brevitas/blob/47d3b31ccdc23d6e0af8c6ddb31efd3abb5b9344/src/brevitas/core/quant/delay.py
