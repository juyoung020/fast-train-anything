# 역전파를 입력 기울기(B)와 가중치 기울기(W)로 나누고 W 계산을 큐에 넣어 버블 자리에서 실행(제로버블) (`deferred-weight-grad`)

- 분류: `async-pipelining`
- 병목: `load-imbalance`
- 사용 저장소: 1개

## 사례

### [deepseek-ai/DualPipe](../../analyses/deepseek-ai__DualPipe.md)

- 근거: [dualpipe/utils.py · WeightGradStore (put / flush / pop)](https://github.com/deepseek-ai/DualPipe/blob/030ce4325f4ebeb437da4ebc6d00a70469dd58ae/dualpipe/utils.py), [dualpipe/dualpipev.py · _backward_compute_chunk(enable_zb), _weight_chunk](https://github.com/deepseek-ai/DualPipe/blob/030ce4325f4ebeb437da4ebc6d00a70469dd58ae/dualpipe/dualpipev.py)
- 학습에 쓰는 법: 파이프라인·다단 모델에서 다음 단계가 기다리는 dgrad만 먼저 보내고 wgrad는 빈 시간에.
- 함정: W 지연 동안 활성·입력이 살아 있어야 해 메모리 증가.

```
class WeightGradStore:
    cache: List[Callable] = []
    funcs_queue = queue.Queue()
```

