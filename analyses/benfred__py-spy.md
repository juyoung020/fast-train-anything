# benfred/py-spy

## 개요
프로세스 밖에서 CPython 메모리를 읽는 Rust 샘플링 프로파일러. 2.3~3.15(free-threaded 포함) 버전별 bindgen 구조체(`src/python_bindings/`)로 스레드 상태·프레임을 복사한다. record(플레임 그래프/speedscope/chrome trace), top, dump 모드.

## 기법
### 외부 샘플링 (`out-of-process-sampling`)
`python_spy.rs::_get_stack_traces`: OS 스레드 활동 조회 → (기본) 프로세스 일시 정지 → `copy_struct(threads_head_address)`로 스레드 목록 → 프레임 복사. `--nonblocking`이면 정지 없이 읽어 부분 스택 가능.
### 지터 샘플링 (`jittered-sampling-interval`)
```rust
let nanos = 1_000_000_000.0 * rand::rng().sample(self.exp);   // 지수 분포 간격
self.desired += Duration::from_nanos(nanos as u64);            // 목표 시각 누적
```
샘플 비용만큼 다음 sleep을 줄이고, 밀리면 Err로 지연 보고. Windows는 `timeBeginPeriod(1)`.
### GIL·유휴 구분 (`gil-idle-aware-sampling`)
`_PyThreadState_Current`가 가리키는 스레드 id로 GIL 보유자, OS 스레드 상태로 유휴 판정. top 뷰에 %GIL.

## 학습에 쓰는 법
`py-spy record -o prof.svg --pid <학습 PID>` / `--native`로 torch C++ 프레임까지. GIL 100%면 스레드 대신 프로세스·GPU 이전.

## 반면교사
고정 주기 샘플링 에일리어싱(issue #94).

## 출처
- https://github.com/benfred/py-spy/blob/dd52a68d37ffc8eb7a2b6da02f3c9c21dec0a043/src/timer.rs
- https://github.com/benfred/py-spy/blob/dd52a68d37ffc8eb7a2b6da02f3c9c21dec0a043/src/python_spy.rs
- https://github.com/benfred/py-spy/blob/dd52a68d37ffc8eb7a2b6da02f3c9c21dec0a043/README.md
