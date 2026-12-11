# projectchrono/chrono — 다물체·다물리 C++ 라이브러리

## 개요
차량·지형·FSI·DEM·센서. CUDA는 `chrono_fsi/sph`(21 .cu), `chrono_dem/gpu`, `chrono_sensor`(OptiX). SPH 이웃 탐색 파이프라인을 읽음.

## 속도 주장
저장소 안 수치 확인 못 함.

## 기법 (`SphCollisionSystem.cu`)
1. **활성 목록 압축**: 활성 플래그 프리픽스 합 → `fillActiveListD`.
2. **셀 해시 정렬 + 공유메모리 경계 탐지**: `calcHashD` → `thrust::sort_by_key` → `findCellStartEndD`(블록+1 공유메모리에 앞 원소 해시 포함, 해시가 바뀌는 곳이 셀 시작/끝).
3. **정렬 순서 재배치**: `reorderDataD`로 SoA 배열을 정렬 순서로(주석: thrust 정렬보다 빠름).
4. **세기→scan→쓰기 2패스 이웃 리스트**: `neighborSearchNum` → `thrust::exclusive_scan` → `neighborSearchID`.

## 반면교사
핫 커널 안 printf 진단(추정상 비용).

## 출처
- https://github.com/projectchrono/chrono/blob/795dff3cc702996b03ac7bac1fa8042d1eb2c81f/src/chrono_fsi/sph/physics/SphCollisionSystem.cu
