# 큰 I/O 를 4MiB 작업으로 쪼개 스레드 풀에서 병렬 pread/pwrite, 1MiB 미만은 스레드 풀 우회 (`parallel-chunked-pread`)

- 분류: `cpu-parallel`
- 병목: `dataloader-stall`, `latency-bound`, `thread-oversubscription`
- 사용 저장소: 1개

## 사례

### [rapidsai/kvikio](../../analyses/rapidsai__kvikio.md)

- 근거: [cpp/include/kvikio/detail/parallel_operation.hpp · submit_task / parallel_io](https://github.com/rapidsai/kvikio/blob/54e10142fe644e846e4547e958506d963c991d54/cpp/include/kvikio/detail/parallel_operation.hpp), [cpp/include/kvikio/defaults.hpp · task_size (기본 4 MiB) / gds_threshold (기본 1 MiB)](https://github.com/rapidsai/kvikio/blob/54e10142fe644e846e4547e958506d963c991d54/cpp/include/kvikio/defaults.hpp)
- 학습에 쓰는 법: 큰 파일 읽기는 고정 크기 조각으로 병렬화, 작은 읽기는 스레드 전환 비용이 더 크므로 직접
- 함정: 기회적 Direct I/O 사용 시 작업 크기는 페이지(4KiB) 배수여야 버퍼드 I/O 폴백을 피함

```
* In order to improve performance of small IO, `.pread()` and `.pwrite()` implement a shortcut
* that circumvent the threadpool and use the POSIX backend directly.
* ... If not set, the default value is 1 MiB.
```

