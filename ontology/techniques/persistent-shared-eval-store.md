# SQLite(WAL) 영속 캐시로 프로세스 간 공유·재시작 이어하기, Manager DictProxy 공유 (`persistent-shared-eval-store`)

- 분류: `data-pipeline`
- 병목: `communication`, `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [gfo-project/Gradient-Free-Optimizers](../../analyses/gfo-project__Gradient-Free-Optimizers.md)

- 근거: [src/gradient_free_optimizers/_storage/_sqlite.py · SQLiteStorage](https://github.com/gfo-project/Gradient-Free-Optimizers/blob/a34e2f106f1a1709652951c9b3a55af3d7b880cc/src/gradient_free_optimizers/_storage/_sqlite.py), [src/gradient_free_optimizers/_memory.py · CachedObjectiveAdapter.memory (DictProxy)](https://github.com/gfo-project/Gradient-Free-Optimizers/blob/a34e2f106f1a1709652951c9b3a55af3d7b880cc/src/gradient_free_optimizers/_memory.py)
- 학습에 쓰는 법: 여러 HPO 워커가 같은 호스트에서 평가 결과를 SQLite 로 공유하고 중단 후 재개한다.
- 함정: NFS/SMB 에서는 파일 잠금이 불안정해 조용한 손상(문서 명시)

```
Stores evaluation results in a local SQLite database with WAL journaling
for concurrent read access. Suitable for single-machine persistence and
multi-process sharing
Not recommended for network filesystems (NFS, SMB).
```

