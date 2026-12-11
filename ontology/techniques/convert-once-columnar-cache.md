# 원본(CSV·엑셀 등)을 한 번 Parquet 로 변환, 있으면 건너뜀, 압축은 lz4(속도)/zstd(크기) 선택 (`convert-once-columnar-cache`)

- 분류: `data-pipeline`
- 병목: `serialization`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [ImperialCollegeLondon/PyProBE](../../analyses/ImperialCollegeLondon__PyProBE.md)

- 근거: [pyprobe/cyclers/basecycler.py · BaseCycler.process](https://github.com/ImperialCollegeLondon/PyProBE/blob/755bb00aa883f3b0cbaf3c225a975701fdcb08ca/pyprobe/cyclers/basecycler.py)
- 학습에 쓰는 법: 롤아웃·로그 데이터를 열 지향 Parquet 캐시로 한 번 바꿔 두고 학습 때 scan 으로 읽는다.
- 함정: 원본이 바뀌어도 출력 파일이 있으면 건너뜀(overwrite_existing 필요)

```
compression_dict = {"uncompressed": "uncompressed", "performance": "lz4", "file size": "zstd"}
if not os.path.exists(str(self.output_data_path)) or self.overwrite_existing:
    pyprobe_dataframe.write_parquet(self.output_data_path, compression=compression_dict[...])
```

