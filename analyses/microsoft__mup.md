# microsoft/mup

## Overview
The official implementation of μP (Maximal Update Parametrization) and μTransfer. The idea: if initialization, multipliers and lr are corrected by width multiples so that the size of each layer's activation update stays constant as width grows, the optimal hyperparameters found on a small model are also optimal on a large model. Archived 2024-07.

## Speed claims
No numbers at the code level. The gain is the HPO cost saving of "replacing large-model HPO with small-model HPO".

## Techniques
### 1. Width-correction rules (mup-width-hparam-transfer)
```python
# MuAdam: a matrix with two 'infinite' (width) dimensions
group['lr'] /= width_mult;  group['weight_decay'] *= width_mult   # if not decoupled
# MuReadout.forward
return super().forward(self.output_mult * x / self.width_mult())
# attention: query @ key.T * 8 / d   (instead of 1/sqrt(d))
```
- infshape: automatically decides which dimension is the width by comparing the shapes of the base and delta models.
- SGD family has different rules (vector lr ×width, matrix lr ÷ the fan_in/fan_out ratio).

### 2. coord check (coord-check-verification)
A forward hook records per-layer output l1/std by width and step → if the curves explode or vanish as width grows, it is a bug. Check with a large lr.

### 3. Zero-initialized readout (zero-init-readout)

## Use in training
- If you plan to grow the policy network, parameterize with μP (or a Muon-style shape correction) from the start and do HPO at a small width.
- Run the coord check as a 5-minute pre-check before scaling up.

## Sources
- https://github.com/microsoft/mup/blob/19814971934ef91dd546f88e913fc963e096d11c/mup/optim.py
- https://github.com/microsoft/mup/blob/19814971934ef91dd546f88e913fc963e096d11c/mup/layer.py
- https://github.com/microsoft/mup/blob/19814971934ef91dd546f88e913fc963e096d11c/mup/coord_check.py
- https://github.com/microsoft/mup/blob/19814971934ef91dd546f88e913fc963e096d11c/README.md
