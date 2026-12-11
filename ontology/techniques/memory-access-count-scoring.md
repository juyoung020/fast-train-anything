# 시뮬레이터로 스레드당 전역·공유 메모리 읽기/쓰기 횟수를 세어 상한과 비교 (`memory-access-count-scoring`)

- 분류: `measurement`
- 병목: `developer-time`, `memory-bandwidth`
- 사용 저장소: 1개

## 사례

### [srush/GPU-Puzzles](../../analyses/srush__GPU-Puzzles.md)

- 근거: [lib.py · CudaProblem.score (in_reads, out_writes, shared_reads, shared_writes)](https://github.com/srush/GPU-Puzzles/blob/b3c4b237d7f0dc6d82055b753c8ea6e0cbb845eb/lib.py)
- 학습에 쓰는 법: GPU 없이도 커널 설계안의 스레드당 HBM 접근 수를 세어 타일링 효과를 미리 검증
- 함정: 실행 시간이 아니라 접근 횟수 — 병합·뱅크 충돌은 반영 안 됨

```
count["out_writes"] += 1 / count["shared_writes"] += 1
count["shared_reads"] += 1 / count["in_reads"] += 1
Score (Max Per Thread):
| Global Reads | Global Writes | Shared Reads | Shared Writes |
```

