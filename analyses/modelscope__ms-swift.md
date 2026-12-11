# modelscope/ms-swift

## 개요
ModelScope 의 파인튜닝·RLHF 통합 프레임워크. 고유 커널은 거의 없고 ring-flash-attention·verl·TransformerEngine 의 속도 기법을 통합한 형태. 학습 루프 쪽에서 볼 만한 것은 패킹·시퀀스 병렬·활성 오프로드·LISA.

## 속도 주장
README 에 체계적 수치 없음(모델 지원 범위 위주). speed_claims 비움.

## 기법
- **다중 프로세스 binpack 패킹** — 1000 개 묶음마다 `binpacking.to_constant_volume`, 워커 프로세스 병렬. 전처리 시간을 코어 수로 나눔. [packing.py](https://github.com/modelscope/ms-swift/blob/bdc7c9b459593c53995094950520c4f28b10b3d4/swift/dataset/packing.py)
- **Ulysses all-to-all SP** — 시퀀스 분할→헤드 분할 all-to-all, 역전파는 축을 바꾼 같은 all-to-all. 헤드 수 한계를 넘는 배수는 링으로. [ulysses.py](https://github.com/modelscope/ms-swift/blob/bdc7c9b459593c53995094950520c4f28b10b3d4/swift/sequence_parallel/ulysses.py)
- **zigzag 링 어텐션** — 앞·뒤 반쪽 블록으로 인과 부하 균형, `out -= sigmoid(block_lse-lse)*(out-block_out)`, `lse -= logsigmoid(lse-block_lse)` 의 지수 없는 안정 누적, KV 송수신을 계산과 겹침. [zigzag_ring_attn.py](https://github.com/modelscope/ms-swift/blob/bdc7c9b459593c53995094950520c4f28b10b3d4/swift/sequence_parallel/zigzag_ring_attn.py)
- **이중 버퍼 그룹 활성 오프로드** — d2h·h2d 전용 스트림, 그룹 커밋 때 한 그룹 늦게 일괄 오프로드, 역전파에서 한 그룹 앞서 프리페치, 같은 저장소 텐서는 한 번만 복사. [activation_cpu_offload.py](https://github.com/modelscope/ms-swift/blob/bdc7c9b459593c53995094950520c4f28b10b3d4/swift/callbacks/activation_cpu_offload.py)
- **LISA** — 일정 스텝마다 무작위 n 층만 requires_grad. [lisa.py](https://github.com/modelscope/ms-swift/blob/bdc7c9b459593c53995094950520c4f28b10b3d4/swift/callbacks/lisa.py)

## 검증
zigzag 링 어텐션 단위 테스트(tests/sequence_parallel/test_zigzag_ring_attn.py)와 패킹 테스트 존재. 성능 벤치는 저장소에 없음.

## 반면교사
- 동기 오프로드 핸들러는 계산 스트림에서 복사해 계산을 막음 — 비동기 이중 버퍼판을 써야 함.
- LISA 는 옵티마이저 상태를 활성 층 기준으로 만들지 않으면 메모리 이득이 없음.

## 출처
- https://github.com/modelscope/ms-swift/blob/bdc7c9b459593c53995094950520c4f28b10b3d4/swift/dataset/packing.py
- https://github.com/modelscope/ms-swift/blob/bdc7c9b459593c53995094950520c4f28b10b3d4/swift/sequence_parallel/ulysses.py
- https://github.com/modelscope/ms-swift/blob/bdc7c9b459593c53995094950520c4f28b10b3d4/swift/sequence_parallel/zigzag_ring_attn.py
- https://github.com/modelscope/ms-swift/blob/bdc7c9b459593c53995094950520c4f28b10b3d4/swift/callbacks/activation_cpu_offload.py
- https://github.com/modelscope/ms-swift/blob/bdc7c9b459593c53995094950520c4f28b10b3d4/swift/callbacks/lisa.py
