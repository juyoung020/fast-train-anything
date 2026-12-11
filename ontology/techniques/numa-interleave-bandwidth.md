# 상주 가중치를 NUMA 노드에 인터리브해 메모리 컨트롤러 둘 다 사용 (`numa-interleave-bandwidth`)

- 분류: `memory-layout`
- 병목: `memory-bandwidth`
- 사용 저장소: 2개

다른 이름: 데이터를 사용할 스레드가 병렬 초기화(첫 접촉)해 NUMA 지역 메모리에 배치 / 상주 가중치를 NUMA 노드에 인터리브해 메모리 컨트롤러 둘 다 사용

## 사례

### [JustVugg/colibri](../../analyses/JustVugg__colibri.md)

- 근거: [docs/experiments/glm52-decode-failure-ledger-2026-07-31.md · Whole-expert NUMA ownership (rejected)](https://github.com/JustVugg/colibri/blob/3f367b9bd0b426db1856948c0df94219e1b1a0b7/docs/experiments/glm52-decode-failure-ledger-2026-07-31.md)
- 효과: claim: 인터리브 8.84–8.92 tok/s vs 노드 전속 6.16 tok/s; source: docs/experiments/glm52-decode-failure-ledger-2026-07-31.md; conditions: 6x RTX 5090 듀얼 소켓
- 학습에 쓰는 법: 듀얼 소켓 CPU 에서 환경·버퍼를 돌릴 때 큰 배열은 인터리브해 대역폭을 합친다.
- 함정: cudaHostAlloc 고정 메모리는 NUMA 인터리브를 깨 CPU 대역폭 38 GB/s 로 하락

### [jeffhammond/STREAM](../../analyses/jeffhammond__STREAM.md)

- 근거: [stream.c · #pragma omp parallel for (초기화 루프)](https://github.com/jeffhammond/STREAM/blob/6703f7504a38a8da96b353cadafa64d3c2d7a2d3/stream.c)
- 학습에 쓰는 법: 다중 소켓 서버에서 롤아웃 버퍼는 사용할 워커 스레드가 직접 초기화
- 함정: 메인 스레드가 혼자 초기화하면 모든 페이지가 한 소켓에 몰림

