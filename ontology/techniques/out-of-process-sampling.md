# 대상 프로세스 메모리를 외부에서 읽어 스택 샘플링(계측 코드 없이) (`out-of-process-sampling`)

- 분류: `diagnose`
- 병목: `measurement-error`, `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [benfred/py-spy](../../analyses/benfred__py-spy.md)

- 근거: [src/python_spy.rs · PythonSpy::_get_stack_traces](https://github.com/benfred/py-spy/blob/dd52a68d37ffc8eb7a2b6da02f3c9c21dec0a043/src/python_spy.rs), [src/python_bindings/v3_12_0.rs · bindgen 생성 인터프리터 구조체](https://github.com/benfred/py-spy/blob/dd52a68d37ffc8eb7a2b6da02f3c9c21dec0a043/src/python_bindings/v3_12_0.rs)
- 학습에 쓰는 법: 장시간 RL 학습 프로세스에 py-spy record/dump로 붙여 파이썬 쪽 병목(환경 스텝·로깅·데이터로더)을 바로 확인
- 함정: --nonblocking은 대상을 멈추지 않지만 읽기가 원자적이지 않아 가끔 부분 스택·오류 샘플
- 함정: Linux에서 ptrace 권한 필요(컨테이너는 SYS_PTRACE)

```
let _lock = if self.config.blocking == LockingStrategy::Lock {
    Some(self.process.lock().context("Failed to suspend process")?)
} ...
.copy_struct(self.layout.threads_head_address)
```

