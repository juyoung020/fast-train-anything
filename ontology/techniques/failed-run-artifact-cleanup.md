# 실패한 실행의 큰 필드 파일은 지우고 로그·수렴 기록만 보존 (`failed-run-artifact-cleanup`)

- 분류: `data-pipeline`
- 병목: `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [OwenTWebb/slipstream](../../analyses/OwenTWebb__slipstream.md)

- 근거: [backend/app/runner.py · Runner._clean_if_failed](https://github.com/OwenTWebb/slipstream/blob/11a127cfa138ca7a73b39753df79719809ca4c9b/backend/app/runner.py)
- 학습에 쓰는 법: 실패한 학습 실행의 체크포인트는 지우고 로그·곡선만 남겨 디스크를 지킨다

