# 참고 문서: Gemini 1.0 / 2.5 / Gemma 3 학습 인프라
출처: https://arxiv.org/abs/2312.11805 , https://arxiv.org/abs/2507.06261 , https://arxiv.org/abs/2503.19786

## 수치 인용
- Gemini 1: "TPUv4 accelerators are deployed in "SuperPods" of 4096 chips"; 광 스위치로 4x4x4 큐브를 "arbitrary 3D torus topologies in around 10 seconds" 재구성. 슈퍼포드 안 모델 병렬, 슈퍼포드 간 데이터 병렬.
- "redundant in-memory copies of the model state" → 복제본에서 즉시 복구; "goodput ... increased from 85% to 97%".
- SDC: "SDC events to impact training every week or two"; 결정적 재실행으로 격리. 단일 파이썬 프로세스(Pathways single controller).
- Gemini 2.5: TPUv5p "8960-chip pods" 동기 DP. 슬라이스 단위 탄력: 중단당 "tens of seconds", 복구 중 "around 97% throughput", 탄력 없으면 "10 or more minute". 장애 "multiple times per hour".
- Split-phase SDC: 수상한 스텝 즉시 재실행 + 장치별 중간 체크섬 비교, "within a few minutes" 식별, "around 0.25% of steps were replayed", 그중 "6%" 실제 손상.
- Gemma 3: TPUv5e 512(1B)~TPUv5p 6144(27B), ZeRO-3 옵티마이저 샤딩, 멀티포드 DCN 데이터 복제 리덕션, 증류 "256 logits per token", QAT 약 5,000 스텝, 14T 토큰(27B).

## 연결 기법 (ontology/repos/ref__google.yaml)
slice-granularity-elastic-training, sdc-deterministic-replay-checksum, in-memory-replica-recovery, single-controller-async-dataflow, sparse-teacher-logit-distillation, zero-redundancy-optimizer
