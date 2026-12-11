# 워커 수 = min(코어/2, 6, 메모리 예산 / (120 MB + 40 B×파일 문자 수)). 두 개도 안 들어가면 직렬 (`memory-aware-worker-count`)

- 분류: `thread-sync-reduction`
- 병목: `load-imbalance`, `memory-capacity`, `thread-oversubscription`
- 사용 저장소: 2개

다른 이름: CPU 수·워커당 예상 메모리·상한으로 프로세스 수를 정하고 결정 근거를 매니페스트에 기록 / 워커 수 = min(코어/2, 6, 메모리 예산 / (120 MB + 40 B×파일 문자 수)). 두 개도 안 들어가면 직렬

## 사례

### [CNCKitchen/meshStep](../../analyses/CNCKitchen__meshStep.md)

- 근거: [src/mesh/pool.ts · defaultThreads (byCores = min(6, hardwareConcurrency/2), byMemory)](https://github.com/CNCKitchen/meshStep/blob/42d112de947e14dbcde1e1e86b66a6fbedb216ad/src/mesh/pool.ts)
- 학습에 쓰는 법: 병렬도는 코어 수만이 아니라 워커당 메모리와 직렬 부분까지 보고 정한다.
- 함정: 6개를 넘기면 이득이 적다(혼자 해야 하는 일이 지배, 주석)

### [GH-X-ST/Nausicaa](../../analyses/GH-X-ST__Nausicaa.md)

- 근거: [03_Control/03_Primitives/dense_archive_runtime.py · worker_count_decision / WorkerCountDecision.as_manifest_fields](https://github.com/GH-X-ST/Nausicaa/blob/78e75e8d1c710569ac5aff081053e34d57f5d45a/03_Control/03_Primitives/dense_archive_runtime.py)
- 학습에 쓰는 법: 병렬 롤아웃 워커 수를 코어 수만이 아니라 메모리 예산으로 제한해 스왑·OOM 을 막고, 결정 이유를 로그에 남긴다.

```
if max_workers is not None and candidate > int(max_workers):
    candidate = int(max_workers)
    fallback_reasons.append(f"capped_by_max_workers_{int(max_workers)}")
```

