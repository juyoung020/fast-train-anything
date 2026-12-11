# microsoft/mscclpp 분석

커밋 800fd558a18ad3229493366be5edf5509806f098

## 개요
"GPU 주도 통신 스택". 채널을 장치 핸들로 커널에 넘겨 한 스레드가 `put/get/signal/flush/wait` 을 호출. MemoryChannel(NVLink 직접), PortChannel(프록시 경유 IB), SwitchChannel(NVLS). 응용 맞춤 집합 통신을 직접 짜고 계산과 융합하는 것이 목적.

## 속도 주장
README 의 NCCL 대비 그림만 있음(수치 텍스트 없음).

## 기법
- **장치측 채널 (device-side-channel-primitives)**: 계산 커널 끝에서 바로 put → 커널 경계·호스트 동기화 제거.
- **LL16/LL8 패킷 (flag-in-data-protocol)**: `packet_device.hpp`, NCCL LL 과 같은 원리.
- **세대 깃발 + 이중 스크래치 (epoch-flag-double-buffer)**: `allreduce_allpair_packet.cu` 에서 블록별 깃발을 장치 메모리에 두고 호출마다 +1, 스크래치는 `flag % numScratchBuff` 로 교대 → 버퍼 정리 불필요, 그래프 재생에도 안전.
- **크기별 변형 커널 (algo-variant-per-size)**: allpair_packet, fullmesh, nvls_packet, nvls_block/warp_pipeline, rsag, rsag_pipeline, zero_copy.

## 검증
언어 패키지 단위 시험, H100/MI300X CI, NCCL/RCCL 테스트 실행.

## 학습에 쓰는 법
반복 교환 버퍼는 세대 번호로 memset 제거. 다중 GPU 시뮬 헤일로를 계산 커널 안에서 put.

## 출처
- https://github.com/microsoft/mscclpp/blob/800fd558a18ad3229493366be5edf5509806f098/README.md
- https://github.com/microsoft/mscclpp/blob/800fd558a18ad3229493366be5edf5509806f098/include/mscclpp/packet_device.hpp
- https://github.com/microsoft/mscclpp/blob/800fd558a18ad3229493366be5edf5509806f098/src/ext/collectives/allreduce/allreduce_allpair_packet.cu
