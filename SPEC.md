# DiffAttnLab — Interactive Differential Transformer Laboratory

**Date:** 2026-07-26
**Paper:** *Differential Transformer* — Ye, Dong, Xia, Sun, Zhu, Huang, Wei (Microsoft Research + Tsinghua). arXiv:2410.05258. Accepted as an **Oral** at ICLR 2025.
**One-liner:** A real, from-scratch (Float64 autodiff) in-browser lab that trains a differential-attention model vs a standard-attention model on a key-information-retrieval task and shows, with live computation, how *subtracting two softmax maps* cancels attention noise.

## Why this topic (novelty / non-duplication)
Cross-checked against all ~70 prior `daily-webapp-*` repos and local folders. Attention *interpretability* appears (circuit tracing, superposition) but **the differential-attention architecture itself has never been built**. It is a narrow, breakthrough, ICLR-2025-Oral architecture change with a clean, gradient-checkable mechanism — an ideal "lab" explainer.

## The science (grounded, not hand-wavy)
Differential attention computes, per head:

```
[Q1;Q2] = X Wq ,  [K1;K2] = X Wk ,  V = X Wv        (Q1,Q2,K1,K2 ∈ R^{N×d}, V ∈ R^{N×2d})
DiffAttn(X) = ( softmax(Q1 K1ᵀ/√d) − λ · softmax(Q2 K2ᵀ/√d) ) V
λ = exp(λq1·λk1) − exp(λq2·λk2) + λ_init       (learnable re-parameterization)
λ_init(l) = 0.8 − 0.6·exp(−0.3·(l−1))          (depth-dependent constant)
head_out = (1 − λ_init) · RMSNorm( DiffAttn(X) )   (GroupNorm-per-head)
```
The subtraction cancels the *common-mode* attention baseline (the ~1/N mass a softmax puts on every token), leaving a sparser map focused on the relevant token — analogous to a differential amplifier rejecting common-mode noise.

## Verified before building the UI (Node)
- **Gradient check:** from-scratch reverse-mode autodiff, finite-difference vs analytic over E, Pos, Wq, Wk, Wv, λ-vectors, Wo, Wout, bout → **max rel err ≈ 2.8e-8 (PASS)**.
- **Learnability:** retrieval-among-distractors → both DIFF & STD reach **100%** in <100 Adam iters (task is content-separable, so accuracy saturates — reported honestly).
- **Headline result (attention noise):** effective query attention mass placed on the needle token, averaged over 200 samples:
  - N=8: **DIFF 68% vs STD 39%**
  - N=16: **DIFF 44% vs STD 24%**
  - N=28: **DIFF 25% vs STD 13%**
  → DIFF concentrates ~2× more mass on the relevant token at every length. This is the paper's central quantitative claim, reproduced live.

## Modules (6)
1. **Mechanism Explorer** — toy needle+distractor sequence; sliders for λ; live heatmaps of A1, A2 and the differential map A1−λA2 plus the query-row bar chart. Shows common-mode cancellation.
2. **Live Trainer** — train DIFF vs STD side-by-side (real autodiff + Adam); live loss & accuracy curves.
3. **Attention Microscope** — on the trained models, pick a test sequence; compare where STD vs DIFF attend; report attention-on-needle % and off-needle "noise mass".
4. **Noise-Concentration Sweep** — sweep N; plot attention-on-needle for DIFF vs STD (the ~2× gap curve).
5. **λ Dynamics** — visualize λ_init depth schedule and the learned λ re-parameterization; explain the (1−λ_init) scaling.
6. **Gradient Check** — in-app finite-difference vs analytic gradient; per-parameter max rel err (~1e-8). Proof it is real computation, not animation.

## Constraints (house style)
Single-file `index.html`, vanilla JS + Canvas, **no fetch / no external libs**, Float64 math, `vercel.json = {"cleanUrls": true}`, MIT license. All heavy compute runs in a way that keeps the UI responsive (chunked training via setTimeout).

## Honesty note
This toy does **not** show a DIFF>STD *accuracy* gap (the clean task is separable) nor a robustness-to-embedding-noise win (tested; STD was marginally better). The reproducible, faithful demonstration is the **attention-concentration / noise-cancellation** metric, which is exactly what the paper measures. The lab states this plainly.
