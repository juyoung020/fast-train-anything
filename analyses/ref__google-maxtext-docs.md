# 참고 문서: MaxText 최적화 문서 (2fd863b)
(maxtext 저장소 기록은 다른 에이전트가 작성; 여기는 그 기록에 없던 문서 기법)
- FSDP prefetch: W(k+1) AG ‖ layer k, unroll=2 이중 버퍼, all_gather(to="reduced"), 피크 fwd 2층/bwd 3층/지연RS 4층. 원격 층 입력은 pinned_host 버퍼로 비동기 DMA.
- 지연 RS: dW(k) RS 를 k-1 재계산과 겹침.
- 배치 분할 8단계: DeepSeek-V3 64칩 −12.6%, 1024칩 −23.5%, combine 정체 13.9→2 ms(−86%).
- 통신 오프로드: v7x SparseCore(SC0=EP, SC1=FSDP), v5p/v6e continuation fusion. scoped VMEM 한도 v5e 64M, v6e 128M, v7x 64M.
- 저정밀: v6e 이하 int8, v7x fp8_full (qwix).
- 데이터: 이전 스텝 손실만 출력해 동기화 방지, 합성 데이터로 목표 스텝 시간 → 로더 단독 측정.
- 탄력 학습: 같은 프로세스에서 elastic_retry, commit_success 마커로 반쯤 쓴 체크포인트 폐기, 재컴파일 생략.
- 비상 체크포인트: 크기 ≈ 파라미터×12B, ramdisk = 2×(크기/호스트) + 10~15%.
- DiLoCo: 바깥 Nesterov SGD.
연결 기법: cross-layer-fsdp-prefetch, deferred-grad-reduce-scatter, sparsecore-collective-offload, dual-microbatch-comm-overlap, in-process-elastic-retry, multi-tier-emergency-checkpoint, diloco-outer-nesterov-sync
