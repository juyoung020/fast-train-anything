# rapidsai/kvikio 분석

커밋 54e10142fe644e846e4547e958506d963c991d54 · relevance partial

## 기법
- **GDS 직접 읽기 (gpudirect-storage-read)**: cuFile, 미지원 시 핀 바운스(16MiB).
- **병렬 조각 pread (parallel-chunked-pread)**: 작업 4MiB, 1MiB 미만 스레드 풀 우회.
- **기회적 Direct I/O (opportunistic-direct-io)**: 정렬 가운데만 O_DIRECT, 비정렬 버퍼는 바운스.
- NVTX 색으로 호출별 작업 묶음 표시.

## 출처
- https://github.com/rapidsai/kvikio/blob/54e10142fe644e846e4547e958506d963c991d54/cpp/include/kvikio/defaults.hpp
- https://github.com/rapidsai/kvikio/blob/54e10142fe644e846e4547e958506d963c991d54/cpp/include/kvikio/detail/parallel_operation.hpp
- https://github.com/rapidsai/kvikio/blob/54e10142fe644e846e4547e958506d963c991d54/cpp/include/kvikio/detail/posix_io.hpp
