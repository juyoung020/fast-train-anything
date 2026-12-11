# waymo-research/waymax — JAX 자율주행 시뮬레이터

## 개요
WOMD 로그 기반, 상태·도로망·신호를 `MaskedArray`(값+유효 마스크)로 고정 shape 표현. 동역학은 가역 자전거 모델·델타. 롤아웃은 `lax.scan`.

## 속도 주장
저장소에 수치 없음.

## 기법
1. **마스크 고정 shape 상태** (`datatypes/array.py::MaskedArray`): 개체 수가 달라도 재컴파일 없음.
2. **scan 롤아웃** (`env/rollout.py::rollout`): 행동·step·지표·보상 전체를 `jax.lax.scan` 하나로.
3. **top-k 도로점 필터** (`roadgraph.py::filter_topk_roadgraph_points`): 무효점 inf 처리 후 `lax.top_k`.
4. **입력 파이프라인** (`dataloader_utils.py::tf_examples_dataset`): 프로세스별 파일 샤드 → interleave(AUTOTUNE) → 호스트별 시드 셔플 → 병렬 map → 병렬 batch(`[local_device_count, per_device]`).

## 학습에 쓰는 법
로그 재생형 환경은 디코딩·전처리를 CPU 병렬 파이프라인으로 숨기고, 장치 쪽은 마스크 고정 shape + scan.

## 반면교사
- 스텝마다 모든 지표를 쌓는 scan 출력은 학습 롤아웃에선 낭비.

## 출처
- https://github.com/waymo-research/waymax/blob/a64dfec9be8576b60d9cecc94f406d9812d4a7d0/waymax/datatypes/array.py
- https://github.com/waymo-research/waymax/blob/a64dfec9be8576b60d9cecc94f406d9812d4a7d0/waymax/env/rollout.py
- https://github.com/waymo-research/waymax/blob/a64dfec9be8576b60d9cecc94f406d9812d4a7d0/waymax/datatypes/roadgraph.py
- https://github.com/waymo-research/waymax/blob/a64dfec9be8576b60d9cecc94f406d9812d4a7d0/waymax/dataloader/dataloader_utils.py
- https://github.com/waymo-research/waymax/blob/a64dfec9be8576b60d9cecc94f406d9812d4a7d0/waymax/dynamics/bicycle_model.py
