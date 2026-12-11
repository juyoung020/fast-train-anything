# google-benchmark MemoryManager 를 glibc mallinfo2 로 구현해 벤치마다 할당 횟수·바이트 보고 (`malloc-counting-benchmark`)

- 분류: `measurement`
- 병목: `memory-roundtrip`
- 사용 저장소: 1개

## 사례

### [RobotLocomotion/drake](../../analyses/RobotLocomotion__drake.md)

- 근거: [tools/performance/fixture_memory_yes.cc · GlibcMemoryManager (num_allocs, total_allocated_bytes, net_heap_growth = uordblks 차이)](https://github.com/RobotLocomotion/drake/blob/b7e435642eec13fdfa17b15b1c892ede74df4c6b/tools/performance/fixture_memory_yes.cc)
- 학습에 쓰는 법: 시간과 함께 할당 수를 같은 표에 찍어 "느린 이유가 할당인가"를 바로 본다.
- 함정: max_bytes_used 는 수집 안 함(0)

