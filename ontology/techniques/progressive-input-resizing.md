# 점진적 해상도 — 0.5배 크기로 시작, 마지막 20%는 원래 크기(4의 배수) (`progressive-input-resizing`)

- 분류: `scheduling-batching`
- 병목: `compute-bound`
- 사용 저장소: 1개

## 사례

### [mosaicml/composer](../../analyses/mosaicml__composer.md)

- 근거: [composer/algorithms/progressive_resizing/progressive_resizing.py · ProgressiveResizing](https://github.com/mosaicml/composer/blob/6405188805a0054b4551ec49e4919c54c971d0e8/composer/algorithms/progressive_resizing/progressive_resizing.py)
- 학습에 쓰는 법: 비전·관측 이미지 학습 초반 비용 절감.

