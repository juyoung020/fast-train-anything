# tonegas/nnodely 분석

- 커밋 9237c71efdb09b38e86632056ea9438960437519 / 별 72 / MIT / relevance: partial

## 개요
FIR·퍼지·국소모델·ODE(Euler/중점/Heun/RK4)·미분/적분 층을 조립해 구조화된 동역학 모델을 만들고 Keras 로 학습. 폐루프 생성(`model.loop()`, `Loop`)과 시스템 식별 지표 검증.

## 기법
1. **scan 롤아웃** (`layers/loop.py`): TF 는 while_loop, 나머지는 keras.ops.scan. 창 이동(`_shift_window`)으로 상태 피드백.
2. **CPU 기본**: README "small models run fastest" on CPU, GPU 는 환경변수로.
3. **창 펼친 데이터로더** (`core/dataloader.py`): 녹화 경계 넘지 않는 창, 시퀀스 단위.

## 학습에 쓰는 법
학습된 동역학 모델로 다단 예측·모델 기반 RL 롤아웃을 할 때 scan 컴파일, 작은 망은 CPU 와 GPU 실측 비교.

## 출처
- https://github.com/tonegas/nnodely/blob/9237c71efdb09b38e86632056ea9438960437519/src/nnodely/layers/loop.py
- https://github.com/tonegas/nnodely/blob/9237c71efdb09b38e86632056ea9438960437519/src/nnodely/core/dataloader.py
- https://github.com/tonegas/nnodely/blob/9237c71efdb09b38e86632056ea9438960437519/README.md
