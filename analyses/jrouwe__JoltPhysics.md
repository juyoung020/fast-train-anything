# jrouwe/JoltPhysics — 멀티코어 CPU 강체 물리

## 개요
AAA 게임용 C++ 물리. GPU 포팅이 아니라 "CPU를 꽉 쓰는 법"(락 없는 잡 시스템, 큰 섬 병렬 분할, SIMD 수학, 결정성)의 참고서.

## 속도 주장
저장소 안 수치 없음(외부 PDF).

## 기법
1. **락 없는 잡 큐** (`Core/JobSystemThreadPool.cpp`): Michael-Scott 큐, 노드는 고정 프리리스트(삭제돼도 메모리 유효), 64비트 포인터에 카운터 → ABA 방지. 세마포어 `Release(min(nJobs, nThreads))`로 필요한 만큼만 깨움.
2. **큰 섬 분할** (`Physics/LargeIslandSplitter.cpp`): 제약을 물체 비공유 split들로, 원자 `uint64 mStatus`에 (split, iteration, item) 묶음 → `fetch_add(cBatchSize)`로 배치 획득. 먼저 일반 load로 확인(원자 남발·카운터 넘침 방지). 나머지는 비병렬 split.
3. **SIMD Vec4** (`Math/Vec4.inl`): SSE4.1/AVX/NEON/RVV 한 소스, `_mm_fmadd_ps` / `vfmaq_f32`, FMA로 정확한 차곱(오차항 보정).
4. **결정성·확장성 측정** (`Docs/PerformanceTest.md`): 상태 해시, `-validate_hash`, 스텝별 상태 기록 대조, 스레드 1..N 자동 스윕.

## 학습에 쓰는 법
CPU 벡터 환경: 락 없는 큐 + 필요한 만큼만 깨우기 + 스레드 수 스윕. 접촉 많은 단일 장면은 split 색칠 병렬.

## 출처
- https://github.com/jrouwe/JoltPhysics/blob/6c9f691d604c3395d2da896122f03f0b195684dd/Jolt/Core/JobSystemThreadPool.cpp
- https://github.com/jrouwe/JoltPhysics/blob/6c9f691d604c3395d2da896122f03f0b195684dd/Jolt/Physics/LargeIslandSplitter.cpp
- https://github.com/jrouwe/JoltPhysics/blob/6c9f691d604c3395d2da896122f03f0b195684dd/Jolt/Physics/LargeIslandSplitter.h
- https://github.com/jrouwe/JoltPhysics/blob/6c9f691d604c3395d2da896122f03f0b195684dd/Jolt/Math/Vec4.inl
- https://github.com/jrouwe/JoltPhysics/blob/6c9f691d604c3395d2da896122f03f0b195684dd/Docs/PerformanceTest.md
