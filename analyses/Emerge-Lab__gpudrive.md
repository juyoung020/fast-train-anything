# Emerge-Lab/gpudrive — Madrona 기반 다중 에이전트 주행 시뮬

## 개요
Waymo Open Motion 시나리오를 Madrona ECS로 GPU 배치 실행. torch/JAX/PufferLib 래퍼.

## 속도 주장
README·논문 제목 "1 million FPS" — 조건은 저장소 안에 없음.

## 기법
1. **라이다 워프 분배** (`sim.cpp::lidarSystem`): GPU 모드에서 `idx = threadIdx.x % 32`, 레인마다 광선 하나 BVH 추적, CPU는 순차 루프(#ifdef).
2. **고정 K 최대 힙 관측** (`knn.hpp::selectKNearestRoadEntities`): 처음 K개로 힙 → 나머지는 top보다 가까울 때만 교체 → O(N log K), 정렬 없음, 모자라면 반경 필터 후 0 패딩. CPU 빌드에서만 전체 정렬로 검증.
3. **상대 좌표 관측**: 에이전트 기준 회전·이동.
4. **닫힌 형식 동역학** (`dynamics.hpp`): 운동학 자전거 모델(`beta = atan(0.5 tanδ)`), 델타 모델.
5. **world 정렬 노드**: 리셋 뒤 `SortArchetypeNode<…, WorldID>`.

## 학습에 쓰는 법
가변 개수 주변 객체 → 고정 K 힙 관측(관측 전처리를 시뮬 커널 안에서). 에이전트 내부 센서 샘플은 워프 레인에.

## 출처
- https://github.com/Emerge-Lab/gpudrive/blob/aa48a431ed127a37610cc2176db30ec73d0c55df/src/sim.cpp
- https://github.com/Emerge-Lab/gpudrive/blob/aa48a431ed127a37610cc2176db30ec73d0c55df/src/knn.hpp
- https://github.com/Emerge-Lab/gpudrive/blob/aa48a431ed127a37610cc2176db30ec73d0c55df/src/dynamics.hpp
