---
title: Only bf16 pools are locked to one GPU architecture; fp32 pools mix architectures
date: 2026-11-29
branch: main
id: l-9c098cf1
scope: repo
status: active
src: agent
touches:
  - server.py
---

## Decided
Keep upstream's rule: pools match on architecture only in bf16 mode. fp32 pools accept any architecture, and the 5x cross-check threshold catches real divergence.

## Tried and ruled out
Requiring an exact architecture match for every pool, fp32 included. It split fp32 volunteers into smaller pools for no correctness gain, and it went against upstream's design, so it was dropped when the fork was reconciled with upstream (2026-11-29).

## Watch out
Before tightening pool matching, check what POOL_BF16 already does ("arch" locks bf16 pools to one architecture plus compute capability, "strict" also locks the card model).

In the code: server.py `_pools_compatible`, `POOL_BF16` (resolves to "arch" by default), `_gpu_arch_class`.
