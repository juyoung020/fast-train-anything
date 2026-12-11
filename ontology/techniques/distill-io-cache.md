# 같은 입력·파라미터로 distill 을 다시 부르면 저장해 둔 입출력 numpy 를 재사용해 블록 재실행을 생략 (`distill-io-cache`)

- 분류: `preprocessing-reduction`
- 병목: `pcie-transfer`, `preprocessing-cost`
- 사용 저장소: 1개

## 사례

### [astroautomata/SymTorch](../../analyses/astroautomata__SymTorch.md)

- 근거: [src/symtorch/SymbolicModel.py · SymbolicModel._check_cache_hit / distill_data](https://github.com/astroautomata/SymTorch/blob/c0a7477cdfb01056fa8833bdf2b04c4ecf7ab1c8/src/symtorch/SymbolicModel.py)
- 학습에 쓰는 법: 반복 평가·증류에서 같은 데이터에 대한 교사 출력은 한 번만 계산해 캐시.
- 함정: 캐시 판정 자체가 입력 전체를 cpu().numpy() 로 옮겨 비교한다.

