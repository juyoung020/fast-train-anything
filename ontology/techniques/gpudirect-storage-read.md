# cuFile(GPUDirect Storage)로 파일을 CPU 바운스 없이 GPU 메모리로 직접 DMA, 미지원 시 핀 바운스 버퍼 호환 모드 (`gpudirect-storage-read`)

- 분류: `preprocessing-reduction`
- 병목: `dataloader-stall`, `memory-roundtrip`, `pcie-transfer`
- 사용 저장소: 1개

## 사례

### [rapidsai/kvikio](../../analyses/rapidsai__kvikio.md)

- 근거: [cpp/include/kvikio/file_handle.hpp · FileHandle::pread / pwrite](https://github.com/rapidsai/kvikio/blob/54e10142fe644e846e4547e958506d963c991d54/cpp/include/kvikio/file_handle.hpp), [cpp/include/kvikio/compat_mode.hpp · CompatMode](https://github.com/rapidsai/kvikio/blob/54e10142fe644e846e4547e958506d963c991d54/cpp/include/kvikio/compat_mode.hpp), [cpp/include/kvikio/bounce_buffer.hpp · 바운스 버퍼 풀](https://github.com/rapidsai/kvikio/blob/54e10142fe644e846e4547e958506d963c991d54/cpp/include/kvikio/bounce_buffer.hpp)
- 학습에 쓰는 법: 대형 오프라인 데이터셋·체크포인트를 GPU 로 바로 읽어 CPU 메모리 복사 한 단계를 없앤다
- 함정: GDS 드라이버·파일 시스템 지원이 없으면 호환 모드(POSIX + 바운스)로 자동 전환되어 기대 성능이 안 나올 수 있음

