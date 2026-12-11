# MmgTools/mmg 분석

## 개요
2D/표면/3D 재격자화 C 라이브러리. 크기 지도(등방/이방)에 맞춰 분할·병합·교환·이동. commit 8ed2259.

## 속도 주장
없음.

## 기법
1. **단위 상자 정규화** — `src/common/scalem.c` `MMG5_scale_meshAndSol`: 경계 상자 최대 변 `delta` 로 나눠 [0,1] 로, 끝에 `MMG5_unscaleMesh`. 허용오차(`MMG5_EPSD`)를 절대값으로 쓸 수 있게 됨.
2. **SCOTCH 재번호화** — `src/common/librnbg.c` `MMG5_kPartBoxCompute`: 그래프 k-분할 결과로 정점 순서 재배열, `libmmg3d.c` 에서 적응 전·후 두 번 호출(마지막은 사용자에게 좋은 번호를 돌려주기 위해).
3. **정점쌍 해시** — `src/common/hash.c`: `key=(KA*a+KB*b)%siz` + 체인, 인접 관계 선형 시간 구성.
4. **점 옥트리** — `src/mmg3d/PRoctree_3d.c`: 새 점 삽입 전 근접 점 검사.
5. **단계 타이머** — `chrono(ON/OFF)`.

## 학습에 쓰는 법
개체·접촉 데이터 재번호화(지역성), 해시 기반 쌍 중복 제거, 관측 정규화.

## 검증
CTest 회귀 + CI 3종 워크플로.

## 출처
- https://github.com/MmgTools/mmg/blob/8ed2259164fa4c90be6301d247ecb1db7bd61228/src/common/scalem.c
- https://github.com/MmgTools/mmg/blob/8ed2259164fa4c90be6301d247ecb1db7bd61228/src/common/librnbg.c
- https://github.com/MmgTools/mmg/blob/8ed2259164fa4c90be6301d247ecb1db7bd61228/src/common/hash.c
- https://github.com/MmgTools/mmg/blob/8ed2259164fa4c90be6301d247ecb1db7bd61228/src/mmg3d/PRoctree_3d.c
- https://github.com/MmgTools/mmg/blob/8ed2259164fa4c90be6301d247ecb1db7bd61228/src/mmg3d/libmmg3d.c
