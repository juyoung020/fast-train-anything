# 전처리 연산들을 Numba njit(nogil=True, fastmath, parallel prange)로 컴파일해 GIL 없는 스레드에서 배치 단위 실행 (`jit-compiled-data-pipeline`)

- 분류: `preprocessing-reduction`
- 병목: `dataloader-stall`, `preprocessing-cost`, `python-overhead`
- 사용 저장소: 1개

## 사례

### [libffcv/ffcv](../../analyses/libffcv__ffcv.md)

- 근거: [ffcv/pipeline/compiler.py · Compiler.compile / get_iterator](https://github.com/libffcv/ffcv/blob/3a12966b3afe3a81733a732e633317d747bfaac7/ffcv/pipeline/compiler.py), [ffcv/loader/epoch_iterator.py · EpochIterator.run](https://github.com/libffcv/ffcv/blob/3a12966b3afe3a81733a732e633317d747bfaac7/ffcv/loader/epoch_iterator.py)
- 학습에 쓰는 법: 관측 전처리·보상 계산 같은 CPU 루프는 Numba nogil 로 컴파일해 프로세스 대신 스레드 병렬(직렬화 비용 0)
- 함정: set_num_threads 가 numba 와 torch 스레드 수를 같이 바꿈 — 학습 쪽 CPU 스레드와 겹치면 과다 구독

```
return njit(signature, fastmath=True, nogil=True, error_model='numpy',
            parallel=parallel)(code)
...
if cls.num_threads > 1: return prange
```

