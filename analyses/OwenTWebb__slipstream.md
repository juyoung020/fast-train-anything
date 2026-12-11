# OwenTWebb/slipstream

commit `11a127cfa138ca7a73b39753df79719809ca4c9b` · Python(FastAPI)+OpenFOAM · relevance: partial

## 개요
STL → snappyHexMesh → simpleFoam(k-ω SST) / rhoSimpleFoam / rhoCentralFoam 데스크톱 가상 풍동. 프롭 액추에이터 디스크, 트림 솔버, 격자 독립성 스윕. 솔버 자체는 OpenFOAM, 속도는 운영 기법에서.

## 속도 주장
| 출처 | 값 |
|---|---|
| README.md | "auto-stop when converged, saving 30–40% of solve time" (조건 미기재) |

## 기법
1. **목적량 기반 자동 정지 (objective-based-convergence)** — `backend/app/runner.py`: 후행 60회 Cd의 std < max(0.002, 0.005·|mean|), 예산 40% 이전 판정 금지, `controlDict` 의 `stopAt` 을 `writeNow` 로 바꿔(runTimeModifiable) 깔끔히 종료.
2. **비물리 해 조기 판정 (physical-sanity-early-abort, 새 기법)** — `_speed_not_physical`: Umax > 10·U0 (반복 ≥ max(100, 0.4·예산)). 주석에 실측: 깨진 형상 공동 제트 자유류 900배, 정상 실행도 시작 2회차 501 m/s 스파이크(25회 내 소멸), 프롭 디스크는 80회까지.
3. **격자 독립성 스윕 (mesh-independence-sweep, 새 기법)** — `backend/app/mesh.py` `next_step`, 허용 2%.
4. **실패 산출물 정리 (failed-run-artifact-cleanup, 새 기법)** — `_clean_if_failed`.
5. 병렬 메싱: `decomposePar` + `mpirun -np n snappyHexMesh -parallel`.

## 학습에 쓰는 법
평가 지표 창 분산 조기 종료, 물리 상한 감시로 발산 롤아웃 차단, 데이터 생성 해상도를 정확도 허용오차로 선택.

## 반면교사
잔차만 보는 수렴 판정은 오염된 힘 적분을 놓친다(코드 주석).

## 출처
- https://github.com/OwenTWebb/slipstream/blob/11a127cfa138ca7a73b39753df79719809ca4c9b/backend/app/runner.py
- https://github.com/OwenTWebb/slipstream/blob/11a127cfa138ca7a73b39753df79719809ca4c9b/backend/app/mesh.py
- https://github.com/OwenTWebb/slipstream/blob/11a127cfa138ca7a73b39753df79719809ca4c9b/README.md
