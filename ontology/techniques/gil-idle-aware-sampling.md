# OS 스레드 상태와 GIL 보유 스레드를 함께 읽어 유휴·GIL 대기 샘플을 분리 (`gil-idle-aware-sampling`)

- 분류: `diagnose`
- 병목: `dataloader-stall`, `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [benfred/py-spy](../../analyses/benfred__py-spy.md)

- 근거: [src/python_spy.rs · thread_activity, get_gil_threadid, gil_only](https://github.com/benfred/py-spy/blob/dd52a68d37ffc8eb7a2b6da02f3c9c21dec0a043/src/python_spy.rs)
- 학습에 쓰는 법: %GIL이 100%에 가까우면 파이썬 스레드 병렬화는 무의미 → 멀티프로세스·네이티브·GPU 이전
- 함정: 확장 모듈이 GIL을 풀고 일하면 --gil 모드에서 안 보임
- 함정: IO 블록 호출은 유휴로 안 잡힐 수 있음(README)

