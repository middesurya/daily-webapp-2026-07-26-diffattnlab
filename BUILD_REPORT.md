# BUILD REPORT — DiffAttnLab (2026-07-26)

## Summary
Built **DiffAttnLab**, an interactive, dependency-free lab for the **Differential Transformer** (arXiv:2410.05258, ICLR 2025 Oral). A from-scratch Float64 reverse-mode autodiff engine trains a differential-attention model and a standard-attention model in-browser and demonstrates differential attention's common-mode noise cancellation. Gradient-checked to ~1e-7.

## Idea selection
- Audited all ~70 existing `daily-webapp-*` repos + local folders. Attention *interpretability* (circuit tracing, superposition) exists, but the **differential-attention architecture** was never built → novel, narrow, breakthrough, ICLR-Oral.
- Discovery grounded via web search: confirmed paper, authors, venue, exact mechanism.

## Verification (before UI, in Node)
- **Autodiff gradient check** over E, Pos, Wq, Wk, Wv, λ-vectors, Wo, Wout, bout: **max rel err 2.8e-8 (PASS)**.
- **Learnability:** first task (associative recall) failed at chance — correctly diagnosed as needing a 2-layer induction head, not an autodiff bug. Switched to **key-information-retrieval among distractors**, single-layer-solvable → **100% in <100 Adam iters**.
- **Headline metric:** attention-on-needle DIFF vs STD = 68/39% (N=8), 44/24% (N=16), 25/13% (N=28) → ~2× concentration at every length.
- **Consolidated engine** (core+model inlined into one browser IIFE): re-ran gradcheck → **6e-9 (PASS)**, catching any consolidation regression before UI.
- **Headless smoke test** (jsdom + stubbed canvas, dpr=2): zero console errors, all 40 element ids resolve, training descends, in-app gradcheck PASS, all tabs render.

## Bugs caught & fixed
1. **Duplicate `const C`** — inlined model and UI both declared `C` in the shared script scope → SyntaxError. Fix: UI reuses the engine's `C`.
2. **`allParamNodes` name collision** — UI wrapper shared the engine's exported function name; because function declarations hoist, `MODEL.allParamNodes` bound to the UI wrapper → infinite recursion (stack overflow). Fix: removed the wrapper, call `M.allParamNodes` directly. (A sed pass briefly produced `M.M.allParamNodes` — caught by re-running the smoke test.)

## Honesty
No DIFF>STD accuracy gap (separable task) and no robustness-to-noise win (tested; STD marginally better). Reported plainly in-app and in README. The reproducible effect is attention concentration — exactly the paper's claim.

## Ship
Single-file `index.html` (vanilla JS + Canvas, no libs, no fetch), `vercel.json={"cleanUrls":true}`, MIT. GitHub: `middesurya/daily-webapp-2026-07-26-diffattnlab`; deployed to Vercel (SSO protection disabled, public content verified).

## Reusable lessons (for CLAUDE.md)
- Single-attention-layer demos can't do *induction* (copy the token that follows a matched key). Pick **direct content-retrieval** tasks (needle among distractors) for 1-layer showcases.
- When a paper's benefit is *structural* (attention sparsity) rather than raw accuracy on a toy, measure and headline the **structural metric** instead of forcing an accuracy gap you can't honestly reproduce.
- Consolidation collisions to watch when inlining Node modules into one IIFE: not just `require`/`module.exports`, but **duplicate top-level `const`/`function` names** across modules and the UI (`C`, `allParamNodes`). Function-declaration hoisting makes a duplicate name silently hijack an exported object's method → infinite recursion. jsdom smoke test catches it instantly.
