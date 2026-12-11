# volcengine/veScale — RaggedShard DTensor (partial)

공개된 것은 DTensor용 비대칭·블록 샤딩 배치 `RaggedShard(dims, local_units)` 와 redistribute 지원뿐이고 예전 4D 병렬 예제는 `legacy/`. 블록 양자화·Muon처럼 블록 경계가 중요한 옵티마이저를 FSDP와 결합할 때 샤드 경계를 블록에 맞추는 아이디어(veScale-FSDP 논문 arXiv 2602.22437). 학습 루프 고속화 코드는 거의 없음.

출처: https://github.com/volcengine/veScale/blob/d9a2957b94647b0cf1e840fe32ee274d4eb930fc/docs/texts/raggedshard.md , https://github.com/volcengine/veScale/blob/d9a2957b94647b0cf1e840fe32ee274d4eb930fc/README.md
