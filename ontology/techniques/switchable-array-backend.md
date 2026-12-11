# config 로 numpy/torch 백엔드·장치·dtype 을 바꾸는 호환 함수 계층 (`switchable-array-backend`)

- 분류: `gpu-residency`
- 병목: `developer-time`
- 사용 저장소: 1개

## 사례

### [pgmpy/pgmpy](../../analyses/pgmpy__pgmpy.md)

- 근거: [pgmpy/utils/compat_fns.py · copy / size](https://github.com/pgmpy/pgmpy/blob/7d66863a2a1ad3d8ba8e8181b6029f67b79bf0ca/pgmpy/utils/compat_fns.py)
- 학습에 쓰는 법: 같은 알고리즘 코드를 CPU numpy 와 GPU torch 에서 돌리게 해 대형 인자를 GPU 에 둔다.

