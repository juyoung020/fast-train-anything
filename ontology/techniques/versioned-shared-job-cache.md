# 동일 요청 작업 공유 + 입력 메타데이터로 버전 매긴 제한 LRU 캐시 + 동시 실행 상한 (`versioned-shared-job-cache`)

- 분류: `data-pipeline`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [K-Dense-AI/k-dense-byok](../../analyses/K-Dense-AI__k-dense-byok.md)

- 근거: [docs/performance.md · Scientific previews](https://github.com/K-Dense-AI/k-dense-byok/blob/6a55f5ce6f4bd9ac7ff75d01ec20d7f27073a9f0/docs/performance.md)
- 학습에 쓰는 법: 추정: 평가·렌더 작업 서버에서 같은 체크포인트 평가 요청을 합치고 결과를 입력 해시로 캐시
- 함정: 처리 도중 입력이 바뀐 결과는 캐시하지 않음(경합 방지)

```
one process-wide queue runs at most two preview jobs. Identical requests share work.
Success-only LRU caching is bounded to 64 entries / 16 MiB / five minutes.
changed inputs during processing are not cached.
```

