# apple/axlearn — JAX 학습 라이브러리 (XLA 플래그·비동기 체크포인트)

## 개요
대규모 JAX 학습 프레임워크. 학습 고속화 재료는 `axlearn/common/compiler_options.py`(세대별 XLA 플래그), `checkpointer.py`, `input_dispatch.py`. relevance partial.

## 기법
1. **XLA 지연 숨김 플래그 묶음**: latency hiding scheduler(+재실행 2), async all-gather/permute/collective fusion, compute-collective 겹침, VMEM 한도 상향(큰 블록), 호스트 오프로드 겹침 24. 주석에 "v6e에서 SC allreduce 오프로드 품질 차이 → 끔" 같은 실측 메모.
2. **비동기 체크포인트 + 동시 GB 제한**.
3. **논리/물리 배치 디스패치**: 일부 호스트만 입력 읽기.

## 학습에 쓰는 법
JAX 학습에서 통신 겹침은 플래그로 먼저 켜 보고, 속도 플래그도 품질 회귀 검사.

## 출처
- https://github.com/apple/axlearn/blob/34aed43c1b6e581c4753d06d7cbeedd5010ef26b/axlearn/common/compiler_options.py
- https://github.com/apple/axlearn/blob/34aed43c1b6e581c4753d06d7cbeedd5010ef26b/axlearn/common/checkpointer.py
- https://github.com/apple/axlearn/blob/34aed43c1b6e581c4753d06d7cbeedd5010ef26b/axlearn/common/input_dispatch.py
