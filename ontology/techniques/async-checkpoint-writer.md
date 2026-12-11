# 최고 모델 체크포인트를 크기 1 큐 데몬 스레드로 비동기 저장 (`async-checkpoint-writer`)

- 분류: `data-pipeline`
- 병목: `host-sync`, `serialization`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [TensorAeroSpace/TensorAeroSpace](../../analyses/TensorAeroSpace__TensorAeroSpace.md)

- 근거: [tensoraerospace/agent/ppo/model.py · _AsyncBestCheckpointSaver](https://github.com/TensorAeroSpace/TensorAeroSpace/blob/c4def9bda8035ec6996ed1a92bf63e14f0f4954e/tensoraerospace/agent/ppo/model.py), [tensoraerospace/agent/ppo/model.py · _atomic_torch_save](https://github.com/TensorAeroSpace/TensorAeroSpace/blob/c4def9bda8035ec6996ed1a92bf63e14f0f4954e/tensoraerospace/agent/ppo/model.py)
- 학습에 쓰는 법: 평가마다 best 체크포인트를 쓰는 학습 루프에서 디스크 쓰기로 GPU 가 멈추지 않게 한다.
- 함정: state_dict 를 CPU 로 떼어(_state_dict_cpu) 넘겨야 학습이 가중치를 덮어쓰는 경쟁이 없다
- 함정: tmp 파일에 쓰고 os.replace 로 원자적 교체
- 함정: best 는 단조라 대기 중인 이전 작업을 버려도 안전하다는 전제

```
self._q = queue.Queue(maxsize=1)
try:
    self._q.put_nowait(job)
except queue.Full:
    _ = self._q.get_nowait()   # 오래된 best 는 버림
    self._q.put_nowait(job)
```

