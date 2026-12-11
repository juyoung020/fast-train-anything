# esa/pygmo2 — 섬 모델 병렬 최적화 (relevance: partial)

## 개요
pagmo2(C++) 위에 얹은 파이썬 바인딩이다. 알고리즘 본체(CMA-ES, NSGA-II, SADE, PSO, IPOPT·NLopt 래퍼 등)는 C++ 쪽에 있다. 이 저장소에는 파이썬 섬(`mp_island`, `ipyparallel_island`)과 배치 평가기(`mp_bfe`, `ipyparallel_bfe`)가 있다. 속도 수치는 없다.

## 기법
1. **비동기 일반화 섬 모델**: 섬마다 독립적으로 진화하고, 토폴로지를 따라 이주하며, 이주 정책(s_policy, r_policy)으로 고른다. 병렬성과 개체군 다양성을 함께 얻는다.
2. **배치 적합도 평가기(bfe)를 알고리즘에서 분리**: 결정벡터 묶음을 한 번에 넘긴다. 문제는 `pickle.dumps(prob)`로 한 번만 직렬화하고 `map_async(..., chunksize)`로 보낸다. 함정: chunksize가 없으면 dv 하나가 작업 하나라서 적합도가 싸면 IPC 비용이 지배한다.
3. **spawn 강제 + SIGINT 무시 풀** (`_mp_utils.py`): fork에 의존하는 플랫폼별 동작을 막는다. Ctrl+C는 메인 프로세스만 받는다. 풀은 전역으로 공유한다.
4. **스레드 안전 수준 선언**: 파이썬 문제 객체는 `thread_safety::none`이라 스레드 섬을 쓸 수 없고 프로세스 섬으로 간다. GIL 획득은 `gil_thread_ensurer`가 맡는다.

## 학습에 쓰는 법
- HPO, ES, PBT를 섬 단위로 돌리고 상위 개체를 이주시킨다.
- 알고리즘과 평가기를 떼어 두면 평가기만 GPU 배치 롤아웃으로 바꿔 끼울 수 있다.
- 롤아웃 워커는 spawn으로 띄운다(CUDA와 fork는 함께 쓰면 안 된다).

## 반면교사
- 싼 적합도 함수를 chunksize 없이 프로세스 풀에 던지는 것.

## 출처
- https://github.com/esa/pygmo2/blob/dd86770687ced2f53278516909532ae5755bfec6/pygmo/_py_bfes.py
- https://github.com/esa/pygmo2/blob/dd86770687ced2f53278516909532ae5755bfec6/pygmo/_py_islands.py
- https://github.com/esa/pygmo2/blob/dd86770687ced2f53278516909532ae5755bfec6/pygmo/_mp_utils.py
- https://github.com/esa/pygmo2/blob/dd86770687ced2f53278516909532ae5755bfec6/pygmo/problem.cpp
