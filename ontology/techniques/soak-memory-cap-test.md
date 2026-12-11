# 장시간 소크 실행에서 10초마다 RSS·스레드·FD를 CSV 기록, 상한 초과 시 종료코드 2 (`soak-memory-cap-test`)

- 분류: `measurement`
- 병목: `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [M-BSquared/CorvusGCS](../../analyses/M-BSquared__CorvusGCS.md)

- 근거: [src/tools/src/soak.rs · corvus-build soak --minutes 15 --csv soak.csv --max-mb 1500](https://github.com/M-BSquared/CorvusGCS/blob/cf47c0a9765796e4c0fe3f8f8395fed2eec50f08/src/tools/src/soak.rs), [.opencode/agents/perf.md · ## The soak run](https://github.com/M-BSquared/CorvusGCS/blob/cf47c0a9765796e4c0fe3f8f8395fed2eec50f08/.opencode/agents/perf.md)
- 학습에 쓰는 법: 장시간 RL 학습·리플레이 버퍼의 메모리 누수를 짧은 소크 실행 + 상한 종료코드로 CI에서 잡는다
- 함정: 개발 프로파일이 아니라 배포 빌드(--release)로 재야 한다(문서 명시)

