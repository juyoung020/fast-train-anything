# jiaweizzhao/GaLore — 기울기 저랭크 투영

## 개요
논문 참조 구현(2024-10 이후 정지). 옵티마이저 래퍼(AdamW/AdamW8bit/Adafactor)가 2D 기울기 G 를 P^T G 로 투영해 r×n 상태로 Adam 을 돌리고, 갱신을 P 로 되돌린다.

## 속도/메모리 주장
RTX 4090 24GB 에서 LLaMA 7B 사전학습(galore_adamw8bit_per_layer + 체크포인트, 배치 16) — 메모리 적합성 주장.

## 기법
- **gradient-lowrank-projection**: `get_orthogonal_matrix` = fp32 SVD, 작은 쪽 차원으로 투영(행≥열이면 Vh[:r]), `update_proj_gap`(200) 마다 갱신, `project_back` 후 scale 곱.
- **층별 갱신 훅**: register_post_accumulate_grad_hook 안에서 step+zero_grad.

## 반면교사
부분공간이 바뀌어도 모멘트를 그대로 써서 좌표 불일치(후속 연구들이 지적). 큰 층 SVD 비용이 주기적 스파이크.

## 출처
- https://github.com/jiaweizzhao/GaLore/blob/2cc66f88cce189e505affbb91042a8e77f5bf4e9/galore_torch/galore_projector.py
- https://github.com/jiaweizzhao/GaLore/blob/2cc66f88cce189e505affbb91042a8e77f5bf4e9/galore_torch/adamw.py
- https://github.com/jiaweizzhao/GaLore/blob/2cc66f88cce189e505affbb91042a8e77f5bf4e9/README.md
