# DroneDB/DroneDB — relevance: none
commit `9bfa876a0c234cd95eb6dbffebabfb027f6e21d3`. 드론 지리공간 데이터 저장·색인·타일/COG/3D 타일 변환 C++ 도구(SQLite/SpatiaLite, GDAL).
학습·시뮬 계산 없음. 일반 기법 두 가지: (1) `src/library/build.cpp` `buildKeyOfRow` — 콘텐츠 해시+타입+속성 빌드 키, `isTargetBuildComplete` 면 재빌드 생략(content-hash-build-cache, 새 기법), (2) `src/library/delta.cpp` 해시 비교 델타(hash-delta-sync, 새 기법). 그 외 빌드 스레드 상한·GDAL 캐시 예산(`build_budget.cpp`), DB 연결 풀(`databasepool.cpp`).
출처: https://github.com/DroneDB/DroneDB/blob/9bfa876a0c234cd95eb6dbffebabfb027f6e21d3/src/library/build.cpp , https://github.com/DroneDB/DroneDB/blob/9bfa876a0c234cd95eb6dbffebabfb027f6e21d3/src/library/delta.cpp
