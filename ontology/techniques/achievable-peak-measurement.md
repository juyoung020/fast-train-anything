# 이론 피크 대신 실측 달성 가능 행렬곱 TFLOPS(MAMF)·지속 TFLOPS(MSMF)를 MFU의 분모로 (`achievable-peak-measurement`)

- 분류: `measurement`
- 병목: `measurement-error`, `tensor-core-underuse`
- 사용 저장소: 1개

## 사례

### [stas00/ml-engineering](../../analyses/stas00__ml-engineering.md)

- 근거: [compute/accelerator/benchmarks/mamf-finder.py · benchmark_mm, measure_boost_burst](https://github.com/stas00/ml-engineering/blob/7b17635e552bbdb6625509951bd1f8afc9900676/compute/accelerator/benchmarks/mamf-finder.py), [compute/accelerator/README.md · MAMF/MSMF 비교표](https://github.com/stas00/ml-engineering/blob/7b17635e552bbdb6625509951bd1f8afc9900676/compute/accelerator/README.md)
- 효과: claim: 반복마다 동기화하면 B200/H200/B300에서 형상에 따라 1.6-19% 손해, 작은 형상 쪽으로 순위 왜곡; source: compute/accelerator/benchmarks/mamf-finder.py; conditions: measure_boost_burst 주석
- 학습에 쓰는 법: MFU = 실측 FLOP/s ÷ MSMF로 계산해야 '아직 짜낼 여지'를 바르게 본다
- 함정: 짧은 버스트(부스트 클록)와 전력 포화 지속값이 10~17%p 차이 — 학습 처리량은 MSMF로 판단
- 함정: 형제 GPU가 바쁘면 전력 공유로 값이 바뀜(siblings_idle 확인)

```
for i in range(total_iterations):
    with torch.no_grad():
        l2_cache.zero_()        # 256MiB 덮어써 캐시 리셋(AMD는 LLC)
        C.copy_(C_rand)         # 출력 행렬 리셋
        start_events[i].record(); op(); end_events[i].record()
arch.synchronize()              # 버스트 전체를 큐잉하고 끝에 한 번만 동기화
```

