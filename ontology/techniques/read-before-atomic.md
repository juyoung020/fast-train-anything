# 원자 RMW 전에 일반 load 로 조건을 먼저 확인해 캐시 줄 핑퐁·카운터 넘침 방지 (`read-before-atomic`)

- 분류: `thread-sync-reduction`
- 병목: `cache-miss`, `lock-contention`
- 사용 저장소: 1개

## 사례

### [jrouwe/JoltPhysics](../../analyses/jrouwe__JoltPhysics.md)

- 근거: [Jolt/Physics/LargeIslandSplitter.cpp · FetchNextBatch (doing a read to avoid hammering an atomic with an atomic subtract)](https://github.com/jrouwe/JoltPhysics/blob/6c9f691d604c3395d2da896122f03f0b195684dd/Jolt/Physics/LargeIslandSplitter.cpp)
- 학습에 쓰는 법: 많은 스레드가 같은 카운터를 폴링할 때 읽기 전용 확인을 앞에

