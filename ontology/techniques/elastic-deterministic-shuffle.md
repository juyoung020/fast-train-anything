# 정준 노드(canonical nodes) 기준 결정론적 전역 순서 — 실제 노드·GPU 수가 바뀌어도 같은 표본 순서·재개 (`elastic-deterministic-shuffle`)

- 분류: `data-pipeline`
- 병목: `correctness-risk`, `dataloader-stall`
- 사용 저장소: 1개

## 사례

### [mosaicml/streaming](../../analyses/mosaicml__streaming.md)

- 근거: [streaming/base/shuffle/py1e.py · get_shuffle_py1e](https://github.com/mosaicml/streaming/blob/1381ca1213fc95b6573efb44e5ec9f85c765ce1c/streaming/base/shuffle/py1e.py), [streaming/base/partition/orig.py · get_partitions_orig](https://github.com/mosaicml/streaming/blob/1381ca1213fc95b6573efb44e5ec9f85c765ce1c/streaming/base/partition/orig.py)
- 학습에 쓰는 법: 선점형(스팟) GPU 에서 중단·재개해도 같은 데이터 순서를 이어 가 학습 곡선 재현성 유지
- 함정: 정준 노드 수와 물리 노드 수는 한쪽이 다른 쪽으로 나누어떨어져야 함
- 함정: 정준 노드 수를 예상 물리 노드보다 크게 잡으라는 문서 권고(노드 경계 넘는 샤드 감소)

```
run_rng = np.random.default_rng(seed)          # 실행 전체 고정 샤드 순서
run_rng.shuffle(spans)
spans, super_spans = divide_spans(spans, num_samples, num_canonical_nodes)
epoch_rng = np.random.default_rng(seed + epoch)  # 에폭마다 노드 안 순서만 바뀜
```

