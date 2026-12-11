# 현재 미분 시드(설계변수→응답)와 무관한 시스템·변수를 그래프 도달성으로 판정해 선형 풀이에서 생략, 결과 캐시 (`relevance-pruning`)

- 분류: `differentiation`
- 병목: `algorithmic-complexity`, `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [OpenMDAO/OpenMDAO](../../analyses/OpenMDAO__OpenMDAO.md)

- 근거: [openmdao/utils/relevance.py · get_relevance (relevance_cache key=(id(model), wrt, of)), Relevance.active / set_seeds](https://github.com/OpenMDAO/OpenMDAO/blob/3cd7292f29081a26a671665c567658deaf98a5ed/openmdao/utils/relevance.py)
- 학습에 쓰는 법: 다중 손실·다중 출력 모델에서 특정 출력의 기울기에 기여하지 않는 하위 계산을 그래프 분석으로 건너뛴다.
- 함정: OPENMDAO_NO_RELEVANCE 환경변수로 끌 수 있음(디버깅용).

