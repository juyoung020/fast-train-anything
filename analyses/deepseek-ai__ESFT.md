# deepseek-ai/ESFT — 전문가 특화 미세조정
과제 샘플(예 131,072 토큰)로 층별 전문가 선택 통계(gate 점수 합 또는 토큰 비율, `get_summary`)를 모아 누적 top_p(예 0.2)까지의 전문가만 학습. `to_buffer` 가 나머지 파라미터를 `register_buffer(persistent=False)` 로 바꿔 기울기·옵티마이저 상태가 아예 생기지 않음.
- EP 학습(train_ep.py): 전문가 파라미터는 DDP 무시 목록에 넣고 직접 동기화, DDP 용 dummy 파라미터, 최하위 학습 층 입력에 requires_grad_ 강제해 모든 랭크 all2all 역전파 횟수 일치(교착 방지), 전문가 상태·옵티마이저는 EP 랭크별 파일 + .tmp 후 교체.
출처: https://github.com/deepseek-ai/ESFT/blob/3746ca74410c92163cc521571dbd17579bfdc962/esft.py , https://github.com/deepseek-ai/ESFT/blob/3746ca74410c92163cc521571dbd17579bfdc962/train_ep.py
