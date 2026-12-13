# Load the whole dataset to GPU as uint8; flips, translations and cutout as batched tensor mask ops (no DataLoader or CPU workers) (`gpu-resident-dataset-augmentation`)

- Category: `preprocessing-reduction`
- Bottleneck: `dataloader-stall`, `gpu-idle`, `pcie-transfer`, `preprocessing-cost`
- Repositories: 1

Also known as: Load the whole dataset to GPU as uint8 and do flips, translations and cutout as batched tensor mask ops (no DataLoader or CPU workers)

## Cases

### [KellerJordan/cifar10-airbench](../../analyses/KellerJordan__cifar10-airbench.md)

- Evidence: [airbench94_muon.py · CifarLoader](https://github.com/KellerJordan/cifar10-airbench/blob/4c1b6d1e3889b037efadcfd5c0ea65b246592362/airbench94_muon.py), [airbench94_muon.py · batch_crop](https://github.com/KellerJordan/cifar10-airbench/blob/4c1b6d1e3889b037efadcfd5c0ea65b246592362/airbench94_muon.py)
- Use in training: Keep small observation/image datasets (offline RL buffers, sim render output) GPU-resident and augment with GPU batch ops — removes CPU preprocessing threads and PCIe waits.
- Pitfalls: random translation via a per-shift mask loop ((2r+1)² or 2·(2r+1) iterations) instead of per-image slicing — for r>2 the separable vertical/horizontal version is faster (comment)
- Pitfalls: storing/transferring as uint8 and converting to half on GPU beats loading fp16 preprocessed data — 4x fewer bytes
- Pitfalls: only when the dataset fits in VRAM

```
data = torch.load(data_path, map_location=torch.device("cuda"))
# It's faster to load+process uint8 data than to load preprocessed fp16 data
self.images = (self.images.half() / 255).permute(0, 3, 1, 2).to(memory_format=torch.channels_last)
shifts = torch.randint(-r, r+1, size=(len(images), 2), device=images.device)
for s in range(-r, r+1):
    mask = (shifts[:, 0] == s); images_tmp[mask] = images[mask, :, r+s:r+s+crop_size, :]
```

