# dlr-gtlab/gtlab-core — relevance: none
DLR 가스터빈 연구용 Qt/C++ 워크플로·데이터 모델 프레임워크. 고속화 수치 코드 없음.
유일한 참고점: 태스크를 memento 사본+QThreadPool 에서 돌리고 diff 만 병합(실행 중 락 없음) — `src/core/process_management/gt_taskrunner.cpp`.
출처: https://github.com/dlr-gtlab/gtlab-core/blob/eee986b379c1f4f3e2b88de6ef73306e527d566c/src/core/process_management/gt_taskrunner.cpp
