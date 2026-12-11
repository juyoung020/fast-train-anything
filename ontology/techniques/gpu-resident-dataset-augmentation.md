# 데이터셋 전체를 GPU 에 uint8 로 올리고 뒤집기·이동·컷아웃을 배치 텐서 마스크 연산으로(DataLoader·CPU 워커 없음) (`gpu-resident-dataset-augmentation`)

- 분류: `preprocessing-reduction`
- 병목: `dataloader-stall`, `gpu-idle`, `pcie-transfer`, `preprocessing-cost`
- 사용 저장소: 1개

## 사례

### [KellerJordan/cifar10-airbench](../../analyses/KellerJordan__cifar10-airbench.md)

- 근거: [airbench94_muon.py · CifarLoader](https://github.com/KellerJordan/cifar10-airbench/blob/4c1b6d1e3889b037efadcfd5c0ea65b246592362/airbench94_muon.py), [airbench94_muon.py · batch_crop](https://github.com/KellerJordan/cifar10-airbench/blob/4c1b6d1e3889b037efadcfd5c0ea65b246592362/airbench94_muon.py)
- 학습에 쓰는 법: 작은 관측·이미지 데이터셋(오프라인 RL 버퍼, 시뮬 렌더 결과)은 GPU 에 상주시키고 증강을 GPU 배치 연산으로 — CPU 전처리 스레드와 PCIe 대기를 없앤다.
- 함정: 무작위 이동을 이미지별 슬라이스 대신 '이동량별 마스크' 루프((2r+1)² 또는 2·(2r+1)회)로 — r>2 면 세로·가로 분리판이 빠르다(주석)
- 함정: uint8 로 저장·전송 후 GPU 에서 half 변환이 fp16 사전처리본 로드보다 빠름 — 바이트 4배→1배
- 함정: 데이터셋이 VRAM 에 들어갈 때만

```
data = torch.load(data_path, map_location=torch.device("cuda"))
# It's faster to load+process uint8 data than to load preprocessed fp16 data
self.images = (self.images.half() / 255).permute(0, 3, 1, 2).to(memory_format=torch.channels_last)
shifts = torch.randint(-r, r+1, size=(len(images), 2), device=images.device)
for s in range(-r, r+1):
    mask = (shifts[:, 0] == s); images_tmp[mask] = images[mask, :, r+s:r+s+crop_size, :]
```

