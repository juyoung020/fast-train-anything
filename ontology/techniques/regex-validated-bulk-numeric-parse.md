# 정규식으로 숫자 블록만 검증한 뒤 np.fromstring/np.frombuffer 로 일괄 변환 (`regex-validated-bulk-numeric-parse`)

- 분류: `preprocessing-reduction`
- 병목: `preprocessing-cost`, `python-overhead`, `serialization`
- 사용 저장소: 1개

## 사례

### [gerlero/foamlib](../../analyses/gerlero__foamlib.md)

- 근거: [src/foamlib/_files/_parsing/_parser.py · _POSSIBLE_FLOAT, np.fromstring(data, sep=' '), _parse_binary_numeric_list (np.frombuffer)](https://github.com/gerlero/foamlib/blob/7d082beaead1883a0be73e83a19f2b388add3d03/src/foamlib/_files/_parsing/_parser.py)
- 학습에 쓰는 법: CFD/시뮬 출력을 학습 데이터로 읽을 때 토큰 단위 파싱 대신 바이트 블록을 NumPy 로 한 번에 변환하고, 가능하면 이진 형식으로 저장한다.
- 함정: 이진 정수 폭(int32/int64)을 모르면 후보 dtype 을 차례로 시도

```
_POSSIBLE_FLOAT = re.compile(rb"[0-9.\-+einfatyEINFATY]++", re.ASCII)
...
ret = np.fromstring(data, sep=" ", dtype=self._dtype)
...
ret = np.frombuffer(contents, dtype=dtype, count=items, offset=pos).copy()
```

