# 가변 길이 SFT 샘플을 오프라인으로 최대 길이까지 패킹(micro_batch=1)해 패딩 연산과 DP 랭크 간 처리 시간 편차 제거 (`offline-sequence-packing`)

- 분류: `preprocessing-reduction`
- 병목: `load-imbalance`, `preprocessing-cost`, `straggler`, `tensor-core-underuse`
- 사용 저장소: 3개

다른 이름: 1000 개 묶음마다 binpacking.to_constant_volume 로 고정 길이 상자에 채우고, 패킹을 여러 프로세스 워커로 병렬 실행 / feature converter 에서 trim_and_pack 으로 패딩 없는 시퀀스 패킹 / 가변 길이 SFT 샘플을 오프라인으로 최대 길이까지 패킹(micro_batch=1)해 패딩 연산과 DP 랭크 간 처리 시간 편차 제거

## 사례

### [NVIDIA-NeMo/Megatron-Bridge](../../analyses/NVIDIA-NeMo__Megatron-Bridge.md)

- 근거: [docs/performance-guide.md · Sequence Packing (enable_offline_packing, packed_sequence_size)](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/2e5d458814049b7b4d9bbd20ec1ce5955d70dda8/docs/performance-guide.md)
- 학습에 쓰는 법: 길이가 들쭉날쭉한 시퀀스·에피소드 배치는 패킹해 패딩 FLOP과 낙오자를 함께 제거.
- 함정: 어텐션 마스크(cu_seqlens)로 문서 경계를 지켜야 한다.

### [google/seqio](../../analyses/google__seqio.md)

- 근거: [seqio/feature_converters.py · trim_and_pack](https://github.com/google/seqio/blob/bfcf0676ed917cdb24dafab0ab8fc9fc4dce4e73/seqio/feature_converters.py)
- 학습에 쓰는 법: 패딩 낭비 제거

### [modelscope/ms-swift](../../analyses/modelscope__ms-swift.md)

- 근거: [swift/dataset/packing.py · calculate_matched_group / _spawn_workers / PACKING_BATCH_SIZE](https://github.com/modelscope/ms-swift/blob/bdc7c9b459593c53995094950520c4f28b10b3d4/swift/dataset/packing.py)
- 학습에 쓰는 법: 학습 시작 전 패킹 시간을 코어 수만큼 줄이고, 학습 루프에는 이미 채워진 고정 길이 배치만 넣는다
- 함정: 1000 개 단위 지역 패킹이라 전역 최적보다 채움률이 약간 낮음(마지막 미완 상자는 다음 묶음으로 넘김)
- 함정: 워커는 multiprocessing 컨텍스트(spawn/fork)를 명시적으로 골라야 CUDA 초기화 충돌을 피함

```
def calculate_matched_group(sequences, packing_length: int, is_finished: bool = True, strategy: str = 'binpack'):
    import binpacking
    sequences = binpacking.to_constant_volume(sequences, packing_length, weight_pos=1)
```

