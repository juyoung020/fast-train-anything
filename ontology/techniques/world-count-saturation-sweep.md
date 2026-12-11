# world 수를 바꿔 처리량·지연·최대 메모리를 측정해 포화점 선택(측정마다 별도 프로세스) (`world-count-saturation-sweep`)

- 분류: `measurement`
- 병목: `low-occupancy`, `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [newton-physics/newton](../../analyses/newton-physics__newton.md)

- 근거: [docs/guide/performance.rst · Scale to multiple worlds](https://github.com/newton-physics/newton/blob/97fed3200ac90944a790de47b5daa90cb8c784bc/docs/guide/performance.rst)
- 학습에 쓰는 법: 환경 수를 늘려가며 SPS 와 스텝 지연이 꺾이는 지점을 찾고, 그 이상은 PPO 배치만 키운다.
- 함정: 다중 GPU 분할 없음 — GPU 마다 별도 모델로 world 분배

```
Until the GPU is saturated, extra worlds add little to the latency, so throughput rises almost
in step with the world count. ... wp.get_mempool_used_mem_high reports the peak. This peak is
process-global and cannot be reset between runs, so measure each world count in its own process.
```

