# horovod/horovod 분석

커밋 369fe98d228e40c374e21a65fb2028e2a78bd0dc · relevance partial · 보관(archived)

## 개요
데이터 병렬 학습의 고전. 백그라운드 스레드가 cycle_time 마다 랭크들이 준비한 텐서를 협상 → 퓨전 → NCCL/MPI all-reduce. PyTorch DDP 의 그래디언트 버킷이 같은 원리.

## 기법
- **퓨전 버퍼 (bucketed-grad-reduce-overlap)**: `controller.cc::FuseResponses` — 같은 타입·장치·dtype·스케일·감산 연산이면 `TensorFusionThresholdBytes` 까지 합침. 배치 memcpy 시 16B 패딩.
- **응답 캐시 (response-cache-bitvector)**: 반복 텐서는 캐시 비트만 교환·AND 합의. barrier 는 캐시 금지.
- **베이지안 자동 튜닝 (bayesian-autotune-comm-params)**: `parameter_manager.cc` — 퓨전 0~64MB, 주기 1~100ms, 점수=바이트/초, 표본 중앙값, warm-up 버림. 계층 all-reduce·캐시 사용 여부도 범주 변수로 튜닝.
- **계층 all-reduce (hierarchical-allreduce)**.

## 학습에 쓰는 법
작은 파라미터가 많은 RL 망은 평탄 버퍼 하나로 all-reduce. 버킷 크기는 초반 처리량 측정으로 자동 선택.

## 출처
- https://github.com/horovod/horovod/blob/369fe98d228e40c374e21a65fb2028e2a78bd0dc/horovod/common/controller.cc
- https://github.com/horovod/horovod/blob/369fe98d228e40c374e21a65fb2028e2a78bd0dc/horovod/common/parameter_manager.cc
- https://github.com/horovod/horovod/blob/369fe98d228e40c374e21a65fb2028e2a78bd0dc/horovod/common/response_cache.h
