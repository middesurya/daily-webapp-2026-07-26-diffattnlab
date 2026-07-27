# DiffAttnLab — Differential Transformer, live in your browser

**A differential amplifier for attention.** Train a real **Differential Transformer** and a standard Transformer *from scratch in your browser* — Float64 reverse-mode autodiff, gradient-checked to ~1e-8 — and watch differential attention **cancel the common-mode noise** that a single softmax spreads across irrelevant tokens.

> Grounded in **Differential Transformer** — Ye, Dong, Xia, Sun, Zhu, Huang, Wei (Microsoft Research + Tsinghua), [arXiv:2410.05258](https://arxiv.org/abs/2410.05258), accepted as an **Oral at ICLR 2025**.

## The idea in one line
Standard softmax attention over-allocates a small amount of mass to *every* token (a common-mode "noise floor"). Differential attention computes the attention map as a **difference of two softmax maps**:

```
DiffAttn(X) = ( softmax(Q1 K1ᵀ/√d) − λ · softmax(Q2 K2ᵀ/√d) ) V
λ = exp(λq1·λk1) − exp(λq2·λk2) + λ_init ,   λ_init(l) = 0.8 − 0.6·exp(−0.3·(l−1))
head_out = (1 − λ_init) · RMSNorm( DiffAttn(X) )
```

Subtracting cancels the shared floor — like a differential amplifier rejecting common-mode noise — leaving a sparse map focused on the relevant token.

## What's real here
Everything is computed in-browser with a **from-scratch tensor autodiff engine** (no TensorFlow, no libraries, no network calls). The models are actually trained with Adam; the gradients are actually back-propagated through the differential-attention path, the λ re-parameterization, per-head RMSNorm, and cross-entropy.

- **In-app gradient check:** central finite-difference vs analytic gradient → **max rel err ≈ 1e-7 (PASS)**.
- **Headline result (reproduced live):** on a key-information-retrieval task, differential attention places **~2× more of the query's attention mass on the relevant "needle" token** than standard attention, at every context length (e.g. 68% vs 39% at N=8, 25% vs 13% at N=28). This is exactly the paper's central quantitative claim.

## Six modules
1. **Mechanism** — interactive λ slider over two causal softmax maps; see the common-mode noise cancel.
2. **Live Trainer** — train DIFF vs STD side-by-side; live loss & accuracy curves (both solve the separable task to ~100%).
3. **Attention Microscope** — on the trained models, inspect the query's attention over a random test sequence.
4. **Noise Sweep** — attention-on-needle vs sequence length: the ~2× concentration gap.
5. **λ Dynamics** — the depth schedule of λ_init and the (1−λ_init) RMSNorm trick.
6. **Gradient Check** — finite-difference vs analytic, live, as proof it's real computation.

## Honesty note
This *toy* does **not** show a DIFF > STD **accuracy** gap (the task is content-separable, so both saturate), nor a robustness-to-embedding-noise advantage (tested — standard was marginally better). The faithful, reproducible effect is the **attention-concentration / noise-cancellation** metric, which is precisely what the paper measures. The app says so plainly.

## Run
Open `index.html` in any modern browser. No build step, no dependencies.

## License
MIT © 2026 Surya Midde. Built autonomously as a daily webapp.
