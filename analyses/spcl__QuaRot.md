# spcl/QuaRot

## 개요
가중치·활성·KV 캐시 모두 4비트(W4A4KV4)를 노리는 회전 기반 양자화. 잔차 흐름 x 에 직교 행렬 Q 를 곱해도 (xQ)(QᵀW)=xW 이므로 출력은 불변인데, 무작위 아다마르 회전은 몇 채널에 몰린 이상치를 전 채널로 고르게 펴서 4비트 양자화 오차가 크게 줄어든다.

## 속도 주장
README 는 정확도(LLaMa2-70B 혼잡도 손실 최대 0.29, 제로샷 99%)만 수치로 제시.

## 기법
### 1. 정규화 접기 → 회전 (`fake_quant/rotation_utils.py`)
- `fuse_layer_norms`: RMSNorm 스케일을 q/k/v·gate/up·lm_head 가중치에 곱해 넣음(float64 계산). 그래야 정규화가 순수 x/‖x‖ 가 되어 회전과 교환.
- 입력 쪽 Linear 는 `W Q`, 출력 쪽(o_proj, down_proj, 임베딩)은 `Qᵀ W`.
- 아다마르 크기가 2ⁿ 이 아니면 K x 2ⁿ 분해(`get_hadK`).

### 2. 온라인 아다마르 (`quarot/nn/hadamard.py`)
down_proj 입력처럼 가중치에 흡수할 수 없는 곳은 fast_hadamard_transform(O(n log n)) 을 실행 중에.

### 3. W4A4 GEMM (`kernels/gemm.cu`, `quant.cu`)
토큰별 대칭 INT4 양자화 커널(니블 패킹) → CUTLASS `int4b_t` 텐서코어 GEMM(INT32 누적) → 행·열 스케일 역양자화(+bias).

### 4. INT4 KV 캐시 (`transformers/kv_cache.py`)
K·V 를 회전 후 비대칭 INT4 로 페이지 캐시에 저장(head_dim/2 바이트), flashinfer 기반 디코드 커널에서 역양자화. q 에도 같은 회전.

## 학습에 쓰는 법
- 저정밀(FP8·INT4) 정책 추론이나 저정밀 학습에서 활성 이상치가 문제면, 정규화 스케일을 접은 뒤 직교 회전을 넣는 것이 출력을 바꾸지 않는 첫 수.
- 관측 정규화 상수도 첫 Linear 에 접어 연산 제거.

## 검증·측정
fake-quant 시뮬로 혼잡도·제로샷 평가. 벤치는 warmup 5회 + sync 로 감싼 perf_counter.

## 반면교사
양자화·GEMM·역양자화를 커널 3개로 나누면 작은 배치에서 왕복 비용이 커진다(추정) — 이후 QServe·nunchaku 는 융합 커널로 해결.

## 출처
- https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/rotation_utils.py
- https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/quarot/kernels/gemm.cu
- https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/quarot/kernels/quant.cu
- https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/quarot/transformers/kv_cache.py
