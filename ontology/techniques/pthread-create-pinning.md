# LD_PRELOAD로 pthread_create를 가로채 새 스레드를 지정 코어에 고정, 관리 스레드는 스킵 마스크로 제외 (`pthread-create-pinning`)

- 분류: `thread-sync-reduction`
- 병목: `cache-miss`, `load-imbalance`, `thread-oversubscription`
- 사용 저장소: 1개

## 사례

### [RRZE-HPC/likwid](../../analyses/RRZE-HPC__likwid.md)

- 근거: [src/pthread-overload/pthread-overload.c · pthread_create, pin_skip_mask (LIKWID_SKIP)](https://github.com/RRZE-HPC/likwid/blob/f63f217d1ddcebfe23fb0586df1495bee69fc940/src/pthread-overload/pthread-overload.c)
- 학습에 쓰는 법: 다중 프로세스·스레드 환경 수집기에서 스레드를 물리 코어에 하나씩 고정해 과다 구독·캐시 이동을 없앤다
- 함정: OpenMP·MPI 런타임이 만드는 관리(shepherd) 스레드까지 고정하면 계산 스레드와 겹침 → 스킵 마스크

```
pthread_create_orig = dlsym(RTLD_NEXT, "pthread_create");
const char *skip_str = getenv("LIKWID_SKIP");
if (skip_str) pin_skip_mask = strtoull(skip_str, NULL, 16);
// If the current thread is in the skip mask, do not pin it.
```

