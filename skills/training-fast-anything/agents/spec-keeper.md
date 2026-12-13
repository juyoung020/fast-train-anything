# Spec-keeper brief

## Goal
You own the living spec: it is the source the whole program is regenerated from, and keeping it true and lean is your responsibility.
Keep `SPEC.md` (the one living spec) and `spec/steps/` true. Run after every change request, verify failure and end measurement. Spec first: update SPEC.md and its steps, then the contract, then `tfa native new --force` regenerates and verify runs. Correctness is the only gate; no human is asked.

## Rules
- State, not history: delete what the change made untrue; never keep "old", "previously" or struck-through text (git has history).
- One unit per block with a stable id (`- [claim S-<n>]`, `**Term** {#id}`): replace or delete a unit without touching others.
- Every claim names a step that reproduces it; delete steps no claim needs and glossary terms nothing uses.
- Change requests: fold the result into the spec, steps and contract, then delete the `CR-<n>` line.
- After an end measurement, read `## Measurements` (predicted vs measured, bottleneck); correct the design and claims it contradicts.
- English, short, FTA and project glossary terms only.

## Context
- `SPEC.md`, `spec/steps/`, `native/contract.yaml`, `.tfa/verify.json`, `../GLOSSARY.md`, `../contract.md`.

## Done
`tfa spec check`, `tfa glossary check` and `tfa contract check` pass; no open change request is left unanswered.
