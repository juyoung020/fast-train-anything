# 마스터는 객체 위치(복제본 기술자)만 정하고 바이트는 클라이언트끼리 등록 버퍼 간 직접 전송 — 중앙 서버가 데이터 경로에 없음 (`control-data-plane-split`)

- 분류: `data-pipeline`
- 병목: `network-bandwidth`, `serialization`
- 사용 저장소: 1개

## 사례

### [kvcache-ai/Mooncake](../../analyses/kvcache-ai__Mooncake.md)

- 근거: [docs/source/design/architecture.md · Mooncake Store (Master Service does not relay object bytes)](https://github.com/kvcache-ai/Mooncake/blob/b5e7c879815b694bc5862431e23d895c112516e0/docs/source/design/architecture.md)
- 학습에 쓰는 법: 체크포인트·리플레이 데이터를 중앙 서버 경유 없이 워커 간 직접 옮긴다

