# 플랫폼 무관하게 spawn 시작 방식 강제 + 풀 생성 중 SIGINT 무시 + 전역 공유 풀 (`spawn-only-process-pool`)

- 분류: `cpu-parallel`
- 병목: `correctness-risk`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [esa/pygmo2](../../analyses/esa__pygmo2.md)

- 근거: [pygmo/_mp_utils.py · _get_spawn_context / _make_pool / _temp_disable_sigint](https://github.com/esa/pygmo2/blob/dd86770687ced2f53278516909532ae5755bfec6/pygmo/_mp_utils.py)
- 학습에 쓰는 법: 다중 프로세스 롤아웃 워커는 fork 의존(CUDA 컨텍스트 복제 문제)을 피하고, Ctrl+C 는 메인만 받게.
- 함정: CPython 구현상 풀 초기화·크기 변경·종료를 다른 스레드에서 못 한다(문서 경고).
- 함정: 종료 전 shutdown_pool 명시 호출 권장.

