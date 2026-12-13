# card: none (4 techniques)

Full card. `tfa card <module>` shows only what is left to apply (hides none/v2 and techniques fta-core parts already embed).

## memory-layout (2)

- [ ] immediate-mesh-batching — 뷰어에서 개체 수천 개를 그릴 때 개체별 draw 대신 버퍼 하나로 모아 그리기 (repos: 1, evidence: nasa/Mirage.jl) [UI text glyph draw-call batching for rendering; no training-loop effect]
- [ ] iterative-butterfly-twiddle-rom — 대칭성으로 테이블 크기를 1/4로 줄이고 2의 거듭제곱 인덱싱은 곱 대신 시프트 — GPU 테이블 보간·상수 메모리 절약에도 같은 원리. (repos: 1, evidence: NawfalMotii79/PLFM_RADAR) [FPGA FFT hardware ROM/shift design; not a CPU/GPU training technique]

## training-loop (1)

- [ ] recoverable-hot-reload-loop — 장시간 학습·시각화 루프에서 보상·관측 코드를 재시작 없이 고치는 핫 리로드 구조의 참고 (repos: 1, evidence: nasa/Mirage.jl) [interactive visualization hot-reload dev loop; not a training speed lever]

## verification (1)

- [ ] formal-verification-cdc — 비동기 파이프라인(수집·학습 스레드 핸드셰이크) 같은 동시성 로직은 테스트보다 속성 검증이 효과적이라는 참고. (repos: 1, evidence: NawfalMotii79/PLFM_RADAR) [FPGA RTL clock-domain-crossing formal proof; no software training path]
