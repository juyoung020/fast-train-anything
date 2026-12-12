# 벤치마크 사이에 GPU 메모리·캐시를 비워 측정 간 간섭 제거 (`clear-memory-between-benchmarks`)

- 분류: `measurement`
- 병목: `measurement-error`, `memory-capacity`
- 사용 저장소: 1개

다른 이름: 벤치 사이 gc + torch.cuda.empty_cache + ipc_collect + wp.synchronize, 프로세스 분리 실행

## 사례

### [google-deepmind/mujoco_playground](../../analyses/google-deepmind__mujoco_playground.md)

- 근거: [mujoco_playground/_src/benchmark.py · clear_gpu_memory](https://github.com/google-deepmind/mujoco_playground/blob/6f0fd184bcc6e14d2cc30cb14a64b3fb0a16c918/mujoco_playground/_src/benchmark.py)
- 학습에 쓰는 법: 여러 환경·설정 벤치를 연달아 돌릴 때 메모리 잔재가 다음 측정에 섞이지 않게.

```
gc.collect()
if torch.cuda.is_available():
  torch.cuda.empty_cache(); torch.cuda.ipc_collect()
wp.synchronize()
```

