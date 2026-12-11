# mlfoundations/open_lm

## 개요
연구용 최소 언어모델 학습 코드(DCLM 계열 실험 기반). 성능 기여는 데이터 파이프라인(오프라인 토큰화·셔플·패킹 → webdataset tar + manifest)과 FSDP 설정, 학습 안정화(z-loss), 가중치 평균. relevance partial: 옵티마이저 영역의 새 알고리즘은 없음.

## 속도 주장
없음.

## 기법
1. **오프라인 토큰화·셔플 샤드 (offline-pretokenize-shuffle-shards)** — 전처리 줄이기: Ray 로 읽기(jsonl/zstd/gzip/tar)→토큰화→고정 길이 2048 패킹→셔플→버퍼 1024 마다 tar flush. 학습 루프에서 토큰화가 사라진다.
2. **manifest 비복원 샘플링 (manifest-sampling-without-replacement)**: 샤드별 시퀀스 수 사전 기록.
3. **z-loss (z-loss-logit-regularization)**: `CE + 1e-4·mean(logsumexp²)`.
4. **poly/EMA 평균 (online-weight-averaging)**.
5. **FSDP (fsdp-prefetch-limit-allgathers, ddp-no-sync-grad-accumulation)**: backward prefetch, limit_all_gathers, bf16 혼합정밀, HYBRID_SHARD(_ZERO2), meta 장치 초기화, 누적 중 no_sync.

## 검증·측정
data_time·forward·backward·batch_time 분리 미터.

## 반면교사
- 매 스텝 `global_loss_tensor.item()`(마스터) — 로깅 주기와 무관한 호스트 동기화.
- time.time() 으로 forward/backward 시간 측정(동기화 없음) — 비동기 커널 때문에 값이 엉뚱한 단계로 몰린다.

## 출처
- https://github.com/mlfoundations/open_lm/blob/9bb92ef1689333534b7057942a20d18a46d1fa52/open_lm/train.py
- https://github.com/mlfoundations/open_lm/blob/9bb92ef1689333534b7057942a20d18a46d1fa52/open_lm/main.py
- https://github.com/mlfoundations/open_lm/blob/9bb92ef1689333534b7057942a20d18a46d1fa52/open_lm/losses.py
- https://github.com/mlfoundations/open_lm/blob/9bb92ef1689333534b7057942a20d18a46d1fa52/open_lm/utils/averaging_utils.py
- https://github.com/mlfoundations/open_lm/blob/9bb92ef1689333534b7057942a20d18a46d1fa52/open_lm/datapreprocess/ray/tokenize_shuffle.py
