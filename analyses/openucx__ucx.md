# openucx/ucx 분석

커밋 b8816ba31116e947681a2259fb3398b00e59d4a9 · relevance partial

## 개요
HPC·AI 통신 프레임워크. UCS(공용 유틸·아키텍처별 복사·등록 캐시) / UCT(전송: IB, 공유메모리, CUDA IPC 등) / UCP(프로토콜 선택: eager·rendezvous). NCCL 플러그인·MPI·Dask·Ray 등의 하부.

## 기법
### 크기별 복사 디스패치 (size-threshold-memcpy-dispatch)
`cpu.c::ucs_x86_nt_buffer_transfer`: 3072B 미만 memcpy → 전체 길이가 nt_dest_threshold 초과면 비시간 저장(AVX2/AVX512, `_mm_stream_*`) → 아니면 ERMS `rep movsb` → 벡터 복사. **원본 NT 프리페치 금지**: Modified 줄이면 되돌림 쓰기로 쓰기 압력 두 배.

### 겹치는 꼬리 복사 (overlapping-tail-copy)
```c
y0 = _mm256_loadu_si256(src);
y1 = _mm256_loadu_si256(src + len - 32);
_mm256_store_si256(dst, y0);
_mm256_storeu_si256(dst + len - 32, y1);
```
33~63B 꼬리를 두 번의 32B 연산으로 처리.

### 등록 캐시 (registration-cache-lru)
`rcache.inl`: 등록 구간을 LRU 로 관리, 락 모드 선택.

### 프로토콜 선택·rendezvous (alpha-beta-cost-model-select, rendezvous-zero-copy)
`proto_select.c`/`proto_perf.c` 가 후보 프로토콜 성능 함수를 크기 구간별로 비교. rndv: GET(수신자 끌어오기), PUT, AM 폴백, ppln(GPU 스테이징 겹치기), rkey_ptr(직접 포인터, 가장 쌈).

## 학습에 쓰는 법
CPU 측 다중 프로세스 환경(벡터 env)의 관측 전달에서 큰 버퍼는 공유메모리 직접 포인터, 대용량 복사는 NT 저장, 핀 메모리는 한 번 등록해 재사용.

## 출처
- https://github.com/openucx/ucx/blob/b8816ba31116e947681a2259fb3398b00e59d4a9/src/ucs/arch/x86_64/cpu.c
- https://github.com/openucx/ucx/blob/b8816ba31116e947681a2259fb3398b00e59d4a9/src/ucs/arch/x86_64/cpu_nt_avx2.inl
- https://github.com/openucx/ucx/blob/b8816ba31116e947681a2259fb3398b00e59d4a9/src/ucs/memory/rcache.inl
- https://github.com/openucx/ucx/blob/b8816ba31116e947681a2259fb3398b00e59d4a9/src/ucp/rndv/AGENTS.md
