# nasa/cape

## 개요
CFD 실행 관리(실행 행렬 → 케이스 폴더 → PBS/Slurm 제출 → 단계별 실행·재시작 → 데이터북 → 보고서 → 보관). 계산은 외부 솔버 몫이라 관련도 partial — 전·후처리 절감 기법이 핵심.

## 속도 주장
없음.

## 기법
1. **C 확장 입출력** (`src/capec_CSVFile.c`, `src/capec_Tri.c`): 행 수 선계수 → NumPy 사전 할당.
2. **케이스 상태 캐시** (`cape/cfdx/cntl.py::CaseCache`).
3. **단계 재시작 + 정지 파일** (`cape/cfdx/casecntl.py`, `CAPE-STOP-PHASE`).
4. **단계별 보관** (`cape/cfdx/archivist.py`: clean / archive / skeleton, tar).
5. **RBF 응답면** (`cape/dkit/rdb.py`).

## 검증·측정
`run_capetest.sh`. 벤치 없음.

## 반면교사
특별히 없음.

## 출처
- https://github.com/nasa/cape/blob/cb833c9bdb2439c5e951454e5f7c10c979597521/src/capec_CSVFile.c
- https://github.com/nasa/cape/blob/cb833c9bdb2439c5e951454e5f7c10c979597521/cape/cfdx/cntl.py
- https://github.com/nasa/cape/blob/cb833c9bdb2439c5e951454e5f7c10c979597521/cape/cfdx/casecntl.py
- https://github.com/nasa/cape/blob/cb833c9bdb2439c5e951454e5f7c10c979597521/cape/cfdx/archivist.py
- https://github.com/nasa/cape/blob/cb833c9bdb2439c5e951454e5f7c10c979597521/cape/dkit/rdb.py
