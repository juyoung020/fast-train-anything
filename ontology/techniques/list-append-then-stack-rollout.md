# 롤아웃 출력 누적을 텐서 cat(O(T^2) 복사) 대신 스텝별 리스트 append 후 마지막에 stack 한 번 (`list-append-then-stack-rollout`)

- 분류: `memory-layout`
- 병목: `algorithmic-complexity`, `memory-roundtrip`
- 사용 저장소: 1개

## 사례

### [pnnl/neuromancer](../../analyses/pnnl__neuromancer.md)

- 근거: [src/neuromancer/system.py · RolloutBuffers](https://github.com/pnnl/neuromancer/blob/3f71d76088711e181624d01d3063af38c5565260/src/neuromancer/system.py)
- 학습에 쓰는 법: 미분 가능한 롤아웃(BPTT·DPC)에서 시간축 누적을 리스트+stack 으로 바꿔 지평선 길이에 대한 2차 복사를 없앤다.
- 함정: 인덱스 오프셋으로 기존 cat 방식과 읽기 의미를 정확히 맞춤(origin, offsets)
- 함정: 구버전 System.cat 메서드가 남아 있음

```
appending to a list is O(1), while concatenating onto a 3-d tensor reallocates and copies
every step accumulated so far. `collapse` stacks the buffers back into 3-d tensors once,
at the end.
...
stacked = {k: torch.stack(self.steps[k], dim=1) for k in self.written}
```

