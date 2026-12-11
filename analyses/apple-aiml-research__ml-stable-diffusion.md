# apple-aiml-research/ml-stable-diffusion 분석

## 개요
SD를 Core ML로 변환(torch2coreml.py)해 Swift 패키지로 실행. ANE 최적화 어텐션·팔레트 압축·그래프 분할. 커밋 `ea2805d`.

## 속도 주장
| 주장 | 출처 | 비고 |
|---|---|---|
| iPhone 14 Pro Max 2.69 iter/s, 종단 7.9 s | README.md | SD2.1 base 512, 6비트, iOS 17 베타 |
| SDXL Unet 4.04비트 혼합 팔레트 | README.md | MBP 레시피 |

## 기법
1. **SPLIT_EINSUM(V2)** (`attention.py`). 헤드별 einsum + 쿼리 512 청크. 짧으면 v1 폴백.
2. **exp2 softmax 분해** — max 감산, x/ln2, exp2, 역수 곱.
3. **k-means 팔레트화** (`fake_palettize`) — 출력/입력 채널 그룹별 LUT.
4. **혼합 비트 레시피** (`build_recipe`) — 층 단독 압축 PSNR ≥ 임계값인 최저 비트 선택, 누적 곡선 확인.
5. **가중치 크기 이등분 청크** (`chunk_mlprogram.py`) — 경계 텐서 fp32 캐스트, 출력 대조.

## 반면교사
- reduceMemory 는 지연 +2 s. 측정 베타 OS.

## 출처
- https://github.com/apple-aiml-research/ml-stable-diffusion/blob/ea2805dc1945be20561c77e5f6d1d9a5a637cda2/python_coreml_stable_diffusion/attention.py
- https://github.com/apple-aiml-research/ml-stable-diffusion/blob/ea2805dc1945be20561c77e5f6d1d9a5a637cda2/python_coreml_stable_diffusion/mixed_bit_compression_pre_analysis.py
- https://github.com/apple-aiml-research/ml-stable-diffusion/blob/ea2805dc1945be20561c77e5f6d1d9a5a637cda2/python_coreml_stable_diffusion/chunk_mlprogram.py
- https://github.com/apple-aiml-research/ml-stable-diffusion/blob/ea2805dc1945be20561c77e5f6d1d9a5a637cda2/README.md
