# huggingface/picotron — 4D 병렬 교육용 최소 구현

## 개요
DP·TP·PP·CP를 각 파일 수백 줄로 구현. 실전 속도보다 원리 학습용(README: 7B 64xH100 MFU 38%, 1.7B 8xH100 약 50%).

## 기법
1. **버킷 DP** (`data_parallel/data_parallel.py`, `bucket.py`): `grad_fn.next_functions[0][0]`(AccumulateGrad)에 훅 → 25MB 버킷 차면 async all-reduce → 역전파 끝 콜백에서 wait. 누적 중엔 동기 생략.
2. **링 어텐션** (`context_parallel/context_parallel.py`): K/V 블록 순환 + `update_out_and_lse`: new_lse = lse + log(1+exp(block_lse−lse)), out = exp(lse−new_lse)·out + exp(block_lse−new_lse)·block_out (sigmoid/logsigmoid 형태로 안정화).
3. **PP**: AFAB와 1F1B.
4. **MFU**: 6N + 12·L·H·S FLOPs/토큰.

## 검증
`tests/test_tensor_parallel.py`: 단일 GPU 대조.

## 학습에 쓰는 법
분산 학습 요소를 직접 짤 때 가장 짧은 정답 코드. 링 어텐션 병합 식은 블록 단위 softmax 어디에나.

## 출처
- https://github.com/huggingface/picotron/blob/59714b1bf25541dbeb6f5a721ed15f6d0768e786/README.md
- https://github.com/huggingface/picotron/blob/59714b1bf25541dbeb6f5a721ed15f6d0768e786/picotron/data_parallel/data_parallel.py
- https://github.com/huggingface/picotron/blob/59714b1bf25541dbeb6f5a721ed15f6d0768e786/picotron/context_parallel/context_parallel.py
- https://github.com/huggingface/picotron/blob/59714b1bf25541dbeb6f5a721ed15f6d0768e786/picotron/pipeline_parallel/pipeline_parallel.py
- https://github.com/huggingface/picotron/blob/59714b1bf25541dbeb6f5a721ed15f6d0768e786/picotron/utils.py
