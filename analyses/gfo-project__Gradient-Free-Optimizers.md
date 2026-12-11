# gfo-project/Gradient-Free-Optimizers

## 개요
이산 격자 탐색 공간의 기울기 없는 최적화 모음(local/global/population/SMBO/grid). ask-tell, 평가 캐시, 분산 백엔드. relevance: partial(HPO).

## 속도 주장
없음. `docs/source/troubleshooting/performance.rst`에 정성적 지침.

## 기법
1. **평가 캐시** (`_memory.py::CachedObjectiveAdapter`): 위치 인덱스 튜플 키. 격자 이산화 덕분에 정확 적중.
2. **SQLite WAL 영속 캐시·프로세스 공유** (`_storage/_sqlite.py`), Manager DictProxy 공유. NFS 금지.
3. **웜스타트**: 이전 search_data 로 캐시·SMBO 학습 데이터 초기화.
4. **분산 평가 백엔드** (`_distributed/_base.py`): 동기 배치/비동기(끝나는 대로).
5. **목적 비용별 알고리즘 선택**: 싼 목적=랜덤·언덕, 비싼=베이지안(GP O(n³)), 100+ 반복=Forest.
6. **획득함수 후보 부분표본** (`smb_opt/smbo.py`): 기본 random 1e6, max_sample_size 1e7.
7. **배열 백엔드 강제 선택** (`GFO_ARRAY_BACKEND`): 조용한 다운그레이드 방지.

## 검증
다중 시드 평균 점수 임계 테스트(`tests/local_test_performance`).

## 반면교사
진행 막대·search_data 누적이 싼 목적에서 오버헤드.

## 출처
- https://github.com/gfo-project/Gradient-Free-Optimizers/blob/a34e2f106f1a1709652951c9b3a55af3d7b880cc/src/gradient_free_optimizers/_memory.py
- https://github.com/gfo-project/Gradient-Free-Optimizers/blob/a34e2f106f1a1709652951c9b3a55af3d7b880cc/src/gradient_free_optimizers/_storage/_sqlite.py
- https://github.com/gfo-project/Gradient-Free-Optimizers/blob/a34e2f106f1a1709652951c9b3a55af3d7b880cc/src/gradient_free_optimizers/_distributed/_base.py
- https://github.com/gfo-project/Gradient-Free-Optimizers/blob/a34e2f106f1a1709652951c9b3a55af3d7b880cc/docs/source/troubleshooting/performance.rst
- https://github.com/gfo-project/Gradient-Free-Optimizers/blob/a34e2f106f1a1709652951c9b3a55af3d7b880cc/src/gradient_free_optimizers/optimizers/smb_opt/smbo.py
