# huggingface/nanotron — 3D 병렬 + ZeRO-1 사전학습

## 개요
SmolLM 계열 학습에 쓰인 HF 학습기. 핫패스: TP 함수(`parallel/tensor_parallel/functional.py`), FP32 기울기 누적(`optim/gradient_accumulator.py`), Nanoset 데이터(`data/nanoset.py`). README에 수치 주장 없음.

## 기법
1. **all-gather와 자기 샤드 matmul 겹침**: column_linear 정방향에서 async all-gather 중 이미 가진 샤드×가중치 계산(주석 다이어그램 w0..w3). 역방향은 all-gather·reduce-scatter 핸들을 wgrad 뒤에 wait.
2. **FP32 누적 단일 평탄 버퍼**: FP32 가중치·기울기를 큰 버퍼 view로 — 누적 중 통신 없음, 마지막에 버퍼 단위 all-reduce.
3. **ZeRO-1** (`optim/zero.py`).
4. **Nanoset 전처리 제거**: 사전 토큰화 + memmap 순차 읽기, 혼합 인덱스 캐시(`build_nanoset_index`).
5. **PP 엔진**: AFAB / 1F1B.

## 학습에 쓰는 법
전처리는 학습 밖에서 한 번만(토큰·특징을 바이너리로) → 학습 루프는 슬라이스만. 통신 대기 시간엔 도착한 부분 먼저 계산.

## 출처
- https://github.com/huggingface/nanotron/blob/a1d47c7ef0f2442a25871e9d5aa4105313d1c37a/src/nanotron/parallel/tensor_parallel/functional.py
- https://github.com/huggingface/nanotron/blob/a1d47c7ef0f2442a25871e9d5aa4105313d1c37a/src/nanotron/optim/gradient_accumulator.py
- https://github.com/huggingface/nanotron/blob/a1d47c7ef0f2442a25871e9d5aa4105313d1c37a/src/nanotron/data/nanoset.py
- https://github.com/huggingface/nanotron/blob/a1d47c7ef0f2442a25871e9d5aa4105313d1c37a/src/nanotron/optim/zero.py
