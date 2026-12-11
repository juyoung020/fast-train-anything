# huggingface/accelerate

## 개요
분산·혼합 정밀도 학습 공통 래퍼. 커널 없음. 속도 관련은 학습 루프 수준의 통신 생략·데이터 공급·오프로드 훅.

## 속도 주장
정량 속도 주장 없음.

## 기법
- **누적 중 all-reduce 생략** — `_do_sync` 가 `step % num_steps` 로 동기 여부 결정, DDP `no_sync`/FSDP2 `set_requires_gradient_sync(False)`. [accelerator.py](https://github.com/huggingface/accelerate/blob/bcc1fe6c8a53945effd3987caf6ee2069148ae84/src/accelerate/accelerator.py)
- **한 배치 앞 읽기 + non_blocking H2D** — DataLoaderShard. [data_loader.py](https://github.com/huggingface/accelerate/blob/bcc1fe6c8a53945effd3987caf6ee2069148ae84/src/accelerate/data_loader.py)
- **rank0 디스패치** — rank0 이 읽어 구조를 broadcast_object_list 로 알리고 텐서 브로드캐스트. 샤딩 불가 데이터용.
- **층별 가중치 오프로드 훅** — AlignDevicesHook 가 forward 직전 올리고 직후 meta 로. [hooks.py](https://github.com/huggingface/accelerate/blob/bcc1fe6c8a53945effd3987caf6ee2069148ae84/src/accelerate/hooks.py)

## 검증
저장소 테스트는 정확성 위주, 성능 벤치 없음.

## 반면교사
- 디스패처는 rank0 병목 + 배치마다 pickle 브로드캐스트(호스트 동기화).
- AlignDevicesHook 는 동기 복사라 학습 핫패스에서 쓰면 GPU 가 PCIe 를 기다림.

## 출처
- https://github.com/huggingface/accelerate/blob/bcc1fe6c8a53945effd3987caf6ee2069148ae84/src/accelerate/accelerator.py
- https://github.com/huggingface/accelerate/blob/bcc1fe6c8a53945effd3987caf6ee2069148ae84/src/accelerate/data_loader.py
- https://github.com/huggingface/accelerate/blob/bcc1fe6c8a53945effd3987caf6ee2069148ae84/src/accelerate/hooks.py
