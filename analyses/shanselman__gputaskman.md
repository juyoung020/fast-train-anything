# shanselman/gputaskman

## 개요
크로스 플랫폼 GPU 작업 관리자(파이썬). NVML·AMD SMI·DXGI·PDH·DRM·Ascend 수집기로 프로세스별 VRAM 과 활동, LLM 프로세스 메모리 분해(가중치/KV/계산). 학습 가속 자체가 아니라 **진단 도구**.

## 속도 주장
없음.

## 기법
1. **프로세스별 VRAM 귀속** — `collector.py`(scan_budget, NVML 미지원 장치 스윕 60 ms/장치 회피), `nvml.py::sample`, `pdh.py`, `drm.py`.
2. **KV 캐시 추정** — `llm.py`: `KV_TYPE_BYTES`(f16=2, q8_0=34/32 …), 토큰당 KV × n_ctx, 런타임 로그 `buffer size` 우선.
3. **기록·재생·비교** — `record.py`, `replay.py`, `compare.py`, `diff.py`.

## 반면교사
- 매 새로고침 전수 스캔, 유휴 언로드 막는 폴링(#141).

## 출처
- https://github.com/shanselman/gputaskman/blob/3f76e8143639486f7d7e719cf102775b1ced11fb/src/gputaskman/llm.py
- https://github.com/shanselman/gputaskman/blob/3f76e8143639486f7d7e719cf102775b1ced11fb/src/gputaskman/collector.py
- https://github.com/shanselman/gputaskman/blob/3f76e8143639486f7d7e719cf102775b1ced11fb/src/gputaskman/nvml.py
