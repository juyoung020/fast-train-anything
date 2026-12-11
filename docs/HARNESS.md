# tfa 하네스 사용서

`tfa`는 Rust 단일 바이너리다. 온톨로지(저장소 기록 → 기법 그래프)를 검사·집계·질의하고, 학습 속도를 공정하게 재는 도구를 함께 준다.

## 빌드
```bash
cd harness && cargo build --release      # → harness/target/release/tfa(.exe)
```
프로젝트 루트는 현재 폴더에서 위로 올라가며 `ontology/vocab.yaml`을 찾아 정한다. 다른 곳에서 부를 땐 `--root <경로>`.

## 온톨로지 명령
| 명령 | 하는 일 | 출력 |
|---|---|---|
| `tfa validate [--strict]` | `ontology/repos/*.yaml`을 `SCHEMA.md`·`vocab.yaml`로 검사, `work/all_repos.txt` 대비 커버리지 | 오류(E)·경고(W) 목록, 오류 있으면 종료 코드 1. `--strict`는 경고·누락 저장소도 출력하고 경고도 실패 처리 |
| `tfa build` | 저장소 기록을 기법 단위로 모음 | `ontology/techniques/<id>.md`, `ontology/index.json`, `docs/CATALOG.md`·`BOTTLENECKS.md`·`SPEED_CLAIMS.md`·`ANTI_PATTERNS.md`·`COVERAGE.md` |
| `tfa query --bottleneck host-sync` | 병목으로 기법 찾기 (`--category`, `--technique <id>`, `--domain`, `--text`도 가능) | 기법 목록(저장소 수 순). `--technique`면 저장소별 근거 링크·효과·학습 적용법 |
| `tfa check-evidence [--repo o/r] [--jobs 8]` | 모든 근거 경로가 기록된 커밋에 실제로 있는지 `gh api`로 확인 | 없는 경로 목록, 결과는 `work/evidence_cache.json`에 캐시 |

## 측정 명령
```bash
tfa bench --name before --warmup 1 --repeat 5 --metric-prefix "SPS=" -- python train.py --iters 200
tfa bench --name after  --warmup 1 --repeat 5 --metric-prefix "SPS=" -- python train.py --iters 200
tfa compare bench/before-*.json bench/after-*.json
```
- `bench`: warm-up 회차를 버리고 반복 측정, 벽시계 시간과(선택) 출력에서 `<prefix><숫자>`의 마지막 값을 처리량 지표로 기록. git 리비전·dirty 여부·GPU 이름·시작 시 GPU 사용률을 JSON(`bench/<name>-<unix>.json`)에 남김
- `compare`: 중앙값 속도비, 지표비. 경고: 반복 간 편차 > 10 %, max/min > 10배(측정 안에 컴파일), dirty 트리, GPU·명령줄이 다름
- 멈추기: 일반 명령이라 Ctrl+C. 측정 대상 프로세스가 실패하면 즉시 중단하고 종료 코드 1

## 주의
- 다른 학습이 GPU를 쓰는 중이면 `provenance.gpu_busy_at_start`에 드러난다. 그 상태의 수치는 비교에 쓰지 않는다.
- `check-evidence`는 GitHub API 한도(시간당 5,000회)를 쓴다. 캐시가 있으니 반복 실행은 새 경로만 확인한다.
