# llnl/hubcast (relevance: none)

- GitHub(소스)와 GitLab(사내 CI) 사이에서 웹훅을 검증하고 브랜치를 미러링하며 CI 상태를 되돌려 보내는 aiohttp 서비스다 (`docs/ARCHITECTURE.md`).
- 학습·시뮬 성능 기법은 없다. 운영 쪽 작은 기법 둘만 있다: 429/5xx 같은 재시도할 수 있는 오류만 지수 백오프(`2**attempt`)로 다시 시도하기(`src/hubcast/retry.py::retry_async`, `clients/utils.py::with_retries`), 그리고 만료 시각에 여유 시간을 두는 토큰 캐시(`clients/utils.py::TokenCache`).
- 학습에 쓰는 법: 원격 평가나 스토리지 워커가 일시적인 오류로 죽지 않게 감쌀 때 쓴다. 속도와는 무관하다.
- 출처: https://github.com/llnl/hubcast/blob/bbf25150f59f81b0941c77c30ce250027f20d96f/src/hubcast/retry.py
