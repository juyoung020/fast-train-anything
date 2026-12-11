# M-BSquared/CorvusGCS — relevance: none
commit `cf47c0a9765796e4c0fe3f8f8395fed2eec50f08`. Rust(egui) 오프라인 지상국: 지도·HUD·센서 보정·파라미터·ULog/tlog 리뷰.
학습·시뮬 계산 없음. 참고 기법: `src/tools/src/soak.rs` 소크 실행(10초마다 RSS·스레드·FD CSV, `--max-mb` 초과 시 종료코드 2, soak-memory-cap-test 새 기법), `.opencode/agents/perf.md` 의 "측정 먼저 → 원인 → 최소 수정 → 같은 측정으로 증명, 고정 가능한 수치는 테스트로" 규칙(pin-gain-with-test 새 기법), 배포 프로파일로만 측정.
출처: https://github.com/M-BSquared/CorvusGCS/blob/cf47c0a9765796e4c0fe3f8f8395fed2eec50f08/.opencode/agents/perf.md , https://github.com/M-BSquared/CorvusGCS/blob/cf47c0a9765796e4c0fe3f8f8395fed2eec50f08/src/tools/src/soak.rs
