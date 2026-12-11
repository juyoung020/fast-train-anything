# training-fast-anything

어떤 학습이든(강화학습·시뮬 기반 학습·ML) 빠르게 만드는 Claude 스킬과, 그 근거가 되는 최적화 기법 온톨로지·하네스.

- `ontology/` — 저장소 291개의 코드 분석 기록(`repos/`), 스키마·어휘, 기법 그래프(`techniques/`, `index.json`)
- `analyses/` — 저장소별 사람용 분석
- `docs/` — 기법 카탈로그, 병목 색인, 속도 주장, 반면교사, 커버리지, 하네스 사용서
- `harness/` — Rust 하네스 `tfa`: 온톨로지 검사·집계·질의 + 최적화 검증 루프(record → diff → gate → A/A bench → enable), MCP 서버, selftest — [사용서](docs/HARNESS.md)
- `skills/training-fast-anything/` — 스킬 본체(SKILL.md 흐름, numerics.md, 분야별 노트)
- 플러그인: `.claude-plugin/`, `.codex-plugin/`, `.agents/plugins/`, `.mcp.json`, `commands/tfa.md`, GitHub Action `action.yml`

빠른 시작: `cd harness && cargo build --release`, `tfa doctor`, `tfa setup`, 그리고 Claude Code 에서 `/tfa python train.py`.

상태: 분석 진행 중.
