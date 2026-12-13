# DLR-RM/NeMO analysis

- Commit 76478815baf2c99002cccbee98426773fa4e59cd / 45 stars / MIT / relevance: none
- "Finding NeMO" few-shot recognition: template views → encoder (DPT, cross-attention) → neural object model → decoder gives 2D-3D correspondences → PnP.
- Not relevant to training speedup. For reference: encode once, decode many times (`src/nemolib/model.py` `encode_images`/`decode_images`); as an anti-pattern, a batch-loop PnP-RANSAC (100,000 iterations).
- Source: https://github.com/DLR-RM/NeMO/blob/76478815baf2c99002cccbee98426773fa4e59cd/src/nemolib/model.py
