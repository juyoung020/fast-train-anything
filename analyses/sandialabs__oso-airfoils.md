# sandialabs/oso-airfoils

## 개요
풍력 익형 설계 GA 스크립트+결과 저장소(대부분 데이터). 평가기 교체(xfoil↔neuralfoil)와 MPI 개체 병렬, NSGA-II 다양성 보정이 기법의 전부.

## 속도 주장
| 주장 | 출처 | 비고 |
|---|---|---|
| neuralfoil 판 노트북 24–48 시간, xfoil 은 128+ 코어 필요 | runfiles/README.md | N_k=8, N_pop=200 |

## 기법
1. **대리모델 평가기 교체** — `runfiles/neuralfoil_wrapper_noprint.py`.
2. **MPI 라운드로빈 평가** — `runfiles/ga_new_generation_mpi_nsga2_v2.py::newGeneration` (`i % size == rank`, gather/bcast).
3. **NSGA-II 중복 제거·1전선 상한** — 같은 파일, docstring에 붕괴 원인 분석.

## 검증·측정
- `mpi_wt_objective_test.py` 정도.

## 반면교사
- 정적 배정 + 평가 시간 편차 → 대기. 파일 복제·데이터 커밋.

## 출처
- https://github.com/sandialabs/oso-airfoils/blob/e13e09db489caeaeabb33d84bd58042de5fea63f/runfiles/ga_new_generation_mpi_nsga2_v2.py
- https://github.com/sandialabs/oso-airfoils/blob/e13e09db489caeaeabb33d84bd58042de5fea63f/runfiles/README.md
