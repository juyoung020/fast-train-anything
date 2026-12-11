# eager 임계값 위로는 RTS/RTR 핸드셰이크 후 원격 GET/PUT 제로카피, 같은 주소 공간이면 직접 포인터 복사 (`rendezvous-zero-copy`)

- 분류: `data-pipeline`
- 병목: `memory-bandwidth`, `memory-roundtrip`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [openucx/ucx](../../analyses/openucx__ucx.md)

- 근거: [src/ucp/rndv/AGENTS.md · Algorithm Map (rndv_get / rndv_put / rndv_ppln / rndv_rkey_ptr)](https://github.com/openucx/ucx/blob/b8816ba31116e947681a2259fb3398b00e59d4a9/src/ucp/rndv/AGENTS.md), [src/ucp/rndv/rndv_ppln.c · pipelined rndv (GPU 스테이징 복사와 네트워크 전송을 조각 단위로 겹침)](https://github.com/openucx/ucx/blob/b8816ba31116e947681a2259fb3398b00e59d4a9/src/ucp/rndv/rndv_ppln.c)
- 학습에 쓰는 법: 프로세스 간 큰 텐서는 복사 대신 공유메모리/IPC 핸들로 넘기고, GPU↔NIC 는 조각 파이프라인으로 겹친다
- 함정: 직접 포인터(rkey_ptr)가 가장 싸다는 문서 설명 — 공유메모리·CUDA IPC 가능 시 우선
- 함정: GPU 스테이징 조각을 mpool_put 으로 직접 반납하면 흐름 제어 깨움이 빠져 요청이 영원히 대기(문서 경고)

