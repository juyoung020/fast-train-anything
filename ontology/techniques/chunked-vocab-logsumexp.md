# 큰 어휘 교차 엔트로피를 어휘 청크별 logsumexp 후 재축약 (`chunked-vocab-logsumexp`)

- 분류: `postprocessing-reduction`
- 병목: `activation-memory`, `low-occupancy`, `memory-bandwidth`, `postprocessing-cost`, `register-pressure`
- 사용 저장소: 2개

다른 이름: 큰 어휘 softmax 를 청크별 (sum, max) 후 재축약하는 2단 softmax_with_temperature / 큰 어휘 교차 엔트로피를 어휘 청크별 logsumexp 후 재축약

## 사례

### [mlc-ai/mlc-llm](../../analyses/mlc-ai__mlc-llm.md)

- 근거: [python/mlc_llm/compiler_pass/attach_softmax_with_temperature.py · AttachSoftmaxWithTemperature, _get_lse_and_softmax_func](https://github.com/mlc-ai/mlc-llm/blob/ca6274826acda36fc87c9f40218a8819318ff6bb/python/mlc_llm/compiler_pass/attach_softmax_with_temperature.py)
- 학습에 쓰는 법: 배치가 작고 어휘가 큰 샘플링 softmax 는 어휘 축을 쪼개 여러 블록이 나눠 계산

```
"""Rewrites one-shot softmax into two-stage softmax."""
```

### [unslothai/unsloth](../../analyses/unslothai__unsloth.md)

- 근거: [unsloth/kernels/cross_entropy_loss.py · _chunked_cross_entropy_forward](https://github.com/unslothai/unsloth/blob/33241dcae03a0f75b42e5e8887ac6fb4c4b57653/unsloth/kernels/cross_entropy_loss.py), [unsloth/kernels/cross_entropy_loss.py · _cross_entropy_backward](https://github.com/unslothai/unsloth/blob/33241dcae03a0f75b42e5e8887ac6fb4c4b57653/unsloth/kernels/cross_entropy_loss.py)
- 효과: claim: B200 에서 8192 청크·4 워프가 65536 청크·32 워프보다 1.5-1.9배; source: unsloth/kernels/cross_entropy_loss.py; conditions: bf16, vocab 128K~262K
- 학습에 쓰는 법: 어휘 15만~26만 모델 SFT/GRPO 손실을 한 행당 한 프로그램 대신 (행, 청크) 2차원 격자로 띄운다
- 함정: 레이블 값의 기울기 exp(x-lse)-1 은 확신 레이블에서 0으로 반올림 → expm1(-loss) 로 계산(Kahan 트릭)
- 함정: 레이블 범위 검사는 torch._assert_async 로 장치에서(호스트 동기화 없음)

```
256K vocab divided in 4 chunks
|-65536-| |-65536-| |-65536-| |-65536-|
Notice we can do logsumexp for each chunk and then
logsumexp[chunk_sum(logsumexp)] == logsumexp
y = tl.where(col_offsets == label_idx, _expm1_neg(loss), y)
```

