# ByteDance-Seed/ByteCheckpoint — 학습을 멈추지 않는 체크포인트

## 개요
NSDI 2025 논문(arXiv 2407.20143)의 공개 구현. `bcp.save/load(path, {"model","optimizer","extra_state"}, framework="fsdp")` 하나로 DDP·FSDP·FSDP2 를 다루고, 로드할 때 새 병렬 설정으로 자동 리샤딩.

## 속도 주장
| 항목 | 값 |
|---|---|
| 학습 정지 시간 | 평균 54.20배 감소 |
| 저장 / 로드 시간 | 최대 9.96배 / 8.80배 |
(오픈소스 체크포인트 시스템 대비, 논문 초록)

## 기법
- **핀 메모리 풀** (`engine/memory_pool.py`): 크기별 세트에서 꺼내 쓰고 반환. 새로 만들 땐 `share_memory_()` 후 `cudaHostRegister`.
- **비동기 쓰기** (`engine/store_engine.py`): D2H 끝나면 학습 재개, 파일 쓰기는 Future.
- **크기 균형 버킷** (`_split_by_size_and_type`): 큰 텐서부터 가장 덜 찬 버킷에.
- **복제 텐서 중복 제거 + 계획 캐시** (`planner/default_planner.py`).
- **로드 시 리샤딩**: 8 GPU 저장 → 4 GPU 재개 데모.

## 학습에 쓰는 법
긴 학습의 체크포인트 주기를 짧게 가져가도 정지 시간이 D2H 수준. RL 에서 학습 체크포인트를 다른 병렬 설정으로 바로 로드.

## 반면교사
- 핀 버퍼 해제 시점을 잘못 잡으면 CUDA 오류 712.

## 출처
- https://github.com/ByteDance-Seed/ByteCheckpoint/blob/6f00167c153f3e65a67240aaa5ef4850a1c740fd/bytecheckpoint/engine/memory_pool.py
- https://github.com/ByteDance-Seed/ByteCheckpoint/blob/6f00167c153f3e65a67240aaa5ef4850a1c740fd/bytecheckpoint/engine/store_engine.py
- https://arxiv.org/abs/2407.20143
