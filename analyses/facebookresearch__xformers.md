# facebookresearch/xformers 분석

## 개요
트랜스포머 빌딩 블록. 지금은 자체 커널보다 FA/CUTLASS/CK 를 감싼 디스패처와 시퀀스 병렬 융합 연산이 핵심. 읽은 커밋 `25217ff`.

## 기법
1. **백엔드 우선순위 디스패치** (`ops/fmha/dispatch.py`) — 백엔드마다 `not_supported_reasons`, 첫 통과 백엔드 사용.
2. **장치 측 신호 동기화** (`ops/sequence_parallel_fused_ops.py`) — IPC 이벤트는 launch 때 프로세스 간 신호가 필요해 launch 가 장벽이 됨 → 대칭 메모리 카운터를 커널로 증가/대기. 대기는 고우선순위 별도 스트림.
3. **통신·계산 겹치기** — memcpy 전용 스트림 + 두 계산 스트림 번갈아 순위별 matmul.
4. **Triton 커널** — RMSNorm, RoPE, split-K 디코딩, 병합.

## 반면교사
- IPC 이벤트 구버전의 launch 장벽(문서화).
- 디스패처가 조용히 느린 백엔드로 떨어질 수 있음.

## 학습에 쓰는 법
다중 GPU 시뮬·학습에서 동기화를 장치 측 플래그로, 통신 조각별로 계산을 바로 시작.

## 출처
- https://github.com/facebookresearch/xformers/blob/25217ff933c4d6d29dcc4e26d487ab8e1c327fc1/xformers/ops/sequence_parallel_fused_ops.py
- https://github.com/facebookresearch/xformers/blob/25217ff933c4d6d29dcc4e26d487ab8e1c327fc1/xformers/ops/fmha/dispatch.py
- https://github.com/facebookresearch/xformers/blob/25217ff933c4d6d29dcc4e26d487ab8e1c327fc1/xformers/ops/_triton/rmsnorm_kernels.py
