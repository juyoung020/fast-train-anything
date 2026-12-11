# 체인 테이블을 균형 불완전 블록 설계(BIBD)로 짜 SSD 하나가 죽어도 그 읽기 트래픽이 나머지 모든 SSD에 1/(n-1)씩 퍼지게(정수계획으로 풂) (`recovery-traffic-spread-chain-placement`)

- 분류: `problem-structure`
- 병목: `load-imbalance`, `straggler`
- 사용 저장소: 1개

## 사례

### [deepseek-ai/3FS](../../analyses/deepseek-ai__3FS.md)

- 근거: [docs/design_notes.md · Balanced traffic during recovery](https://github.com/deepseek-ai/3FS/blob/e23f2af4a0c39a4270888737a35a7327a5e59a5d/docs/design_notes.md)
- 학습에 쓰는 법: 장애 중에도 데이터로더 처리량이 꺾이지 않게 복제 배치를 설계.

