# mlau154/pymead

## 개요
익형 매개변수화 GUI + 유전 알고리즘 형상 최적화(평가는 외부 XFOIL/MSES). 평가 예산을 아끼는 스케줄링이 쓸 만해 partial.

## 속도 주장
없음.

## 기법
1. **싼 유효성 사전 검사** (`pymead/optimization/pop_chrom.py::Chromosome.chk_*`): 기하 제약 실패면 CFD 생략.
2. **넉넉히 띄우고 정원 차면 중단** (`Population.eval_pop_fitness`): imap_unordered, population_size 도달 시 풀·자식 프로세스 종료.
3. **세대 체크포인트 재개** (`shape_optimization.py::write_alg_data/read_alg_data`).

## 검증·측정
pytest. 벤치 없음.

## 반면교사
결과 반영 O(N^2) 재배열, 작업자 print 남발.

## 출처
- https://github.com/mlau154/pymead/blob/8036bd3e3a88a9a0d8104a2aec1fa474fd8a0f56/pymead/optimization/pop_chrom.py
- https://github.com/mlau154/pymead/blob/8036bd3e3a88a9a0d8104a2aec1fa474fd8a0f56/pymead/utils/pymead_mp.py
- https://github.com/mlau154/pymead/blob/8036bd3e3a88a9a0d8104a2aec1fa474fd8a0f56/pymead/optimization/shape_optimization.py
