# 양자화 클리핑 축소율 후보 전부를 Triton 커널 하나에서 평가 (`batched-candidate-grid-search-kernel`)

- 분류: `kernel-fusion`
- 병목: `launch-overhead`, `wallclock-eval-cost`
- 사용 저장소: 1개

다른 이름: 양자화 클리핑 축소율 후보 전부를 Triton 커널 하나에서 평가 — 작은 그룹은 프로그램당 여러 그룹 묶음(packed), 큰 그룹은 분할 후 축소 커널(split+reduce)

## 사례

### [vllm-project/llm-compressor](../../analyses/vllm-project__llm-compressor.md)

- 근거: [src/llmcompressor/observers/grid_search.py · _grid_search_observer_triton](https://github.com/vllm-project/llm-compressor/blob/3c8eed95b637159aa93d716eb859b8fb763c95b2/src/llmcompressor/observers/grid_search.py), [src/llmcompressor/observers/mse.py · MemorylessMSEObserver](https://github.com/vllm-project/llm-compressor/blob/3c8eed95b637159aa93d716eb859b8fb763c95b2/src/llmcompressor/observers/mse.py)
- 학습에 쓰는 법: 하이퍼파라미터·스케일 후보 평가 루프를 파이썬 반복 대신 후보 축을 커널 안으로
- 함정: Triton 경로는 patience(조기 중단) 없이 전체 격자 평가 — eager 경로와 탐색 횟수 다름

```
if total_values <= tile_values:
    block_values = triton.next_power_of_2(total_values)
    tile_qparams = max(1, tile_values // block_values)
    _grid_search_observer_triton_packed_kernel[(triton.cdiv(num_qparams, tile_qparams),)](...)
else:
    _grid_search_observer_triton_split_kernel[(num_qparams * num_chunks,)](...)
    _grid_search_observer_triton_split_reduce_kernel[(num_qparams,)](...)
```

