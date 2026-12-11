---
description: Rebuild this training run from scratch as a fast native program and prove it computes the same thing (training-fast-anything)
argument-hint: "[command that runs training, e.g. python train.py --iters 200]"
---

Use the training-fast-anything skill on this project. Training runs with: $ARGUMENTS

If no command was given, find how training is started (README, scripts, configs) without asking.
Follow the skill's flow (`tfa go --flow native` runs all of it): baseline -> sol -> contract -> native new -> workers -> end measurement -> verify -> repair -> report.
Finish with the few-line report from `tfa report --native`: start speed, end speed, design and ideal lower bounds, verify pass. Report slowdowns as slowdowns.
