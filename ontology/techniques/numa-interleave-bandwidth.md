# 상주 가중치를 NUMA 노드에 인터리브해 메모리 컨트롤러 둘 다 사용 (`numa-interleave-bandwidth`)

- 분류: `cpu-parallel`
- 병목: `memory-bandwidth`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [JustVugg/colibri](../../analyses/JustVugg__colibri.md)

- 근거: [docs/experiments/glm52-decode-failure-ledger-2026-07-31.md · Whole-expert NUMA ownership (rejected)](https://github.com/JustVugg/colibri/blob/3f367b9bd0b426db1856948c0df94219e1b1a0b7/docs/experiments/glm52-decode-failure-ledger-2026-07-31.md)
- 효과: claim: 인터리브 8.84–8.92 tok/s vs 노드 전속 6.16 tok/s; source: docs/experiments/glm52-decode-failure-ledger-2026-07-31.md; conditions: 6x RTX 5090 듀얼 소켓
- 학습에 쓰는 법: 듀얼 소켓 CPU 에서 환경·버퍼를 돌릴 때 큰 배열은 인터리브해 대역폭을 합친다.
- 함정: cudaHostAlloc 고정 메모리는 NUMA 인터리브를 깨 CPU 대역폭 38 GB/s 로 하락

