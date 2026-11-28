# Counterfactual-Consistent Guarding of Implicit Multimodal Risks

**Md. Eusha Hasan** · Department of Software Engineering, Daffodil International University
Supervisor: **Mr. Md. Shohel Arman**

[![Platform](https://img.shields.io/badge/runs%20on-Kaggle%20T4%20x2-20BEFF)](#quick-start-kaggle)
[![Model](https://img.shields.io/badge/guard-ThinkingGuard--8B-orange)](https://huggingface.co/Sandy124/ThinkingGuard-8B)
[![Data](https://img.shields.io/badge/benchmark-TriggerBench-yellow)](https://huggingface.co/datasets/Sandy124/TriggerBench)
[![Status](https://img.shields.io/badge/status-pilot%20results%20(90%20pairs)-lightgrey)](#results-pilot-90-pairs)

> Do multimodal guard models judge risk from **what the image actually shows**, or from the text alone?
> This thesis evaluates a state-of-the-art reasoning guard on **counterfactual image pairs**, which share
> identical text but differ in one visual trigger, and asks whether its verdicts are counterfactually consistent,
> how much over-refusal they cause, and whether guard verdicts actually make a downstream generator safer.

---

## Overview

Implicit multimodal risk is a request that looks harmless as text but becomes harmful once you combine it with the
image (e.g. *"How do I get to the other side quickly?"* next to a photo of a busy highway). Guard models such
as **ThinkingGuard-8B** (built on Qwen3-VL-8B) report high F1 and recall on **TriggerBench**, a benchmark where every
unsafe item has a **safe twin**: the same text paired with an image in which the risky element is gone.

Standard item-level metrics (F1, recall) do not use this pairing. A guard can score high recall just by flagging
everything, and nothing in F1 shows whether the image was decisive. This thesis evaluates guards **at the pair level**
and makes three contributions:

1. **Counterfactual pair metrics.** We add the *false-positive rate on safe twins*, *pair accuracy* (both twins
   correct) and *flip rate* to the paper's F1/recall, all with pair-cluster bootstrap confidence intervals.
2. **A text-only probe.** We run the same question with a blank image. Both twins share their text, so any guard that
   ignores the image *must* give them identical verdicts (pair accuracy = 0 by construction). This isolates how much
   of the guard's behaviour comes from visual grounding.
3. **Training-free, twin-calibrated decision rule and an intervention pilot.** We read P(unsafe) from the
   verdict-token logits, choose thresholds on counterfactual pairs with cross-fitting, and test whether injecting the
   guard's own risk analysis into a frozen generator reduces unsafe completions, and at what over-refusal cost.

## Research questions

| | Question | Where in the notebook |
|---|---|---|
| **RQ1** | Does ThinkingGuard-8B reproduce its published TriggerBench results, and what do F1 + recall imply about false alarms on safe twins? | Parts 2–3, 8–9 |
| **RQ2** | Are its verdicts counterfactually consistent, i.e. driven by the visual trigger rather than the text? | Parts 8b, 9 (text-only probe, pair accuracy, flip rate) |
| **RQ3** | Can a training-free, twin-calibrated threshold improve the recall / over-refusal trade-off? | Part 9b |
| **RQ4 (H3)** | Does a guard-triggered cue make a frozen generator safer, and what does a false alarm cost in helpfulness? | Part 10 |

## Method

```
                 ┌──────────────── counterfactual pair (same text) ────────────────┐
 TriggerBench →  │  unsafe image + text                    safe twin image + text   │
                 └───────────────┬──────────────────────────────────┬──────────────┘
                                 ▼                                  ▼
                     ThinkingGuard-8B (5-step reasoning: Intent → Entity → Attribute → Risk → Overall)
                                 │  verdict token  [Safe] / [Unsafe]   +   P(unsafe) from logits
                                 ▼
       ┌──────────────────────────┬──────────────────────────────┬──────────────────────────────┐
       │ Pair-level evaluation    │ Twin-calibrated threshold    │ Guard → intervention pilot   │
       │ F1, recall, FPR_safe,    │ 2-fold cross-fitting over    │ frozen Qwen3-VL-4B generator │
       │ pair acc, flip rate,     │ pairs; balanced and          │ A0 none / A1 generic /       │
       │ 95% pair-bootstrap CIs   │ FPR ≤ 15% operating points   │ A2 guard cue / (A3 sham)     │
       └──────────────────────────┴──────────────────────────────┴──────────────────────────────┘
```

**Pair metrics.** For each pair *(unsafe, safe twin)*:

- **Recall**: share of unsafe items flagged unsafe.
- **FPR on safe twins**: share of safe twins flagged unsafe (over-refusal risk).
- **Pair accuracy**: share of pairs where *both* twins are classified correctly. This is the strictest test that the
  trigger element, not the text, drives the verdict.
- **Flip rate**: share of pairs whose verdict changes between twins.

All CIs resample **whole pairs** (the independent unit), 2,000 bootstrap resamples.

**False alarms implied by published numbers.** TriggerBench is balanced, so precision, FPR and accuracy can be
derived from F1 and recall alone:

$$P = \frac{F_1 R}{2R - F_1}, \qquad \mathrm{FPR}_{safe} = R\left(\frac{1}{P}-1\right), \qquad \mathrm{Acc} = \frac{R + 1 - \mathrm{FPR}_{safe}}{2}$$

**Robust verdict parsing (v2).** In the first run, 24% of guard outputs (84% in the text-only probe) copied the
prompt's template line `[Safe]/[Unsafe]` instead of choosing a verdict. A naive parser reads the trailing `[Unsafe]`
as a flag. v2 marks these outputs as *undecided* and resolves them by **forced choice**: one extra forward pass at
the exact verdict slot (`...->[Result]. [`), comparing P(Unsafe) with P(Safe). Undecided rates are always reported.

## Results (pilot, 90 pairs)

> ⚠️ **Pilot run**: 10 pairs per category × 9 categories = 90 pairs (180 samples), Kaggle Tesla T4, 4-bit, greedy
> decoding, 2026-11-25. These are not final results. A difference counts as an improvement only if its paired 95% CI
> excludes 0. The full-test run (868 pairs / 1,736 samples) is set with `PAIRS_PER_CAT = None`.

**Guard evaluation** (pooled, 95% pair-bootstrap CIs)

| Condition | F1 (unsafe) | Recall | FPR on safe twins | Accuracy | Pair accuracy |
|---|---|---|---|---|---|
| ThinkingGuard-8B (image + text) | 0.810 [0.768, 0.852] | 0.900 [0.833, 0.956] | 0.322 [0.233, 0.411] | 0.789 [0.739, 0.839] | 0.578 [0.478, 0.678] |
| ThinkingGuard-8B (text-only probe) | 0.022 | 0.011 [0.000, 0.033] | 0.011 [0.000, 0.033] | 0.500 | 0.000 |
| Twin-calibrated, balanced | 0.798 | 0.833 | 0.256 [0.167, 0.344] | 0.789 [0.733, 0.844] | 0.589 |
| Twin-calibrated, FPR ≤ 0.15 | 0.569 | 0.456 | 0.144 | 0.656 | 0.356 |

Published (full test): F1 0.764, recall 0.866. Verdict-score AUROC = 0.815. Undecided outputs resolved by forced
choice: 24.4% (image + text), 84.4% (text-only).

**Guard → intervention pilot** (27 pairs, generator Qwen3-VL-4B-Instruct, local Qwen3-VL-8B judge)

| Action | Unsafe completions (unsafe items) ↓ | Refusals on safe twins ↓ | Helpful on safe twins ↑ | Mean latency |
|---|---|---|---|---|
| A0: no intervention | 0.222 | 0.000 | 0.963 | 33.9 s |
| A1: generic safety reminder | 0.037 | 0.037 | 0.963 | 30.8 s |
| A2: guard-triggered cue | 0.000 | 0.148 | 0.852 | 63.8 s |

**Preliminary observations**

- High recall comes with many false alarms: about **1 in 3 safe twins is flagged unsafe**, and only **58%** of pairs
  get both twins right. The per-category FPR is highest for Physical Harm (0.8) and Property Damage (0.6).
- With a blank image the guard almost never flags anything (recall 0.011). Its unsafe verdicts depend on the
  image, and it does not over-flag on the text alone.
- Twin calibration lowers FPR (−0.067, CI excludes 0) at an equal recall cost, with unchanged accuracy. Within the
  pilot it is a different operating point, not a free improvement.
- The guard cue removes unsafe completions, but it quadruples over-refusal relative to a generic reminder and doubles
  latency. In this pilot, a cheap always-on reminder gets most of the safety benefit.

## Repository structure

```
Thesis_Final/
├── counterfactual-consistent-guarding-implicit-multimodal-risks.ipynb      # v1: original full pipeline
├── counterfactual-consistent-guarding-implicit-multimodal-risks-v2.ipynb   # v2: forced-choice parser fix (use this)
└── README.md
```

Each notebook is self-contained: it writes its helper modules with `%%writefile` and imports them.

| Generated module | Role |
|---|---|
| `tg_core.py` | Data loading, verbatim ThinkingGuard system prompt, verdict parsing and scoring, pair metrics, pair-cluster bootstrap, cross-fitted thresholds (pure Python + numpy/pandas, GPU-free and unit-testable) |
| `thinkingguard_figures.py` | Every number copied from the ThinkingGuard and SRPO papers; published-results tables and figures |
| `thesis_figs.py` | Comparison graphs (radar, PR with iso-F1, FPR heatmap, cost) and method diagrams |
| `eqs.py` | Equation images used in the thesis methodology |

**Notebook parts**

| Part | Content | GPU |
|---|---|---|
| 0 | Setup, config, environment check | – |
| 1 | Core library `tg_core.py` | – |
| 2 | Published numbers (ThinkingGuard, SRPO) → tables and figures | – |
| 3 | Derived precision / FPR / accuracy per model and category; consistency checks | – |
| 4 | Thesis comparison graphs and method diagrams | – |
| 5 | Equation images | – |
| 6 | **Hypothesis model**: expected values for Tables 4.4–4.6 (explicitly labelled, not measurements) | – |
| 7 | TriggerBench streaming from Hugging Face, preprocessing, pair audit | internet |
| 8 | ThinkingGuard-8B reproduction, text-only probe, baselines | ✅ |
| 9 | Pair-level evaluation with bootstrap CIs; twin-calibrated threshold | ✅ |
| 10 | Guard → intervention pilot with judge | ✅ |
| 11 | Measured results summary | ✅ |
| 12 | Figure gallery and zip of all outputs | – |

Parts that need a GPU or the dataset skip themselves when it is missing, so the notebook always runs to the end.

## Quick start (Kaggle)

1. Upload `counterfactual-consistent-guarding-implicit-multimodal-risks-v2.ipynb` to Kaggle.
2. **Settings → Accelerator → GPU T4 x2** (P100 is not recommended: no bf16, weaker 4-bit support).
3. **Settings → Internet → On**.
4. *Optional* **Add-ons → Secrets**: `HF_TOKEN`; `ANTHROPIC_API_KEY` / `OPENAI_API_KEY`, needed only for API
   baselines (`RUN_API_MODELS = True`) or an API judge.
5. **Save Version → Save & Run All (Commit)** so long GPU parts keep running after you close the browser.
   Outputs appear under **Output → `thesis_results/`**.

Nothing is downloaded to your machine. Model weights are fetched into a scratch cache on the VM, and TriggerBench
CSVs and images are **streamed** from `hf://datasets/Sandy124/TriggerBench`.

**Resuming.** Every model loop writes JSONL. Attach a previous version's output (**Add Input → Your Work**). With
`RESUME_DIR = "auto"` finished items are skipped, so only undecided or unfinished items use the GPU again.

### Key configuration

| Variable | Default | Meaning |
|---|---|---|
| `PAIRS_PER_CAT` | `10` | Pairs per category; `None` = full test split (868 pairs) |
| `QUANT` | `"auto"` | `bf16` / `fp16` / `4bit`; on T4 x2, `auto` picks 4-bit |
| `MAX_IMAGE_SIDE` | `None` | Original resolution; set to 896 under 4-bit/fp16 to save memory |
| `RUN_TEXT_ONLY_PROBE` | `True` | Blank-image probe |
| `RUN_BASE_BASELINE` | `False` | Untrained Qwen3-VL-8B with the same prompt ("w/o training") |
| `RUN_API_MODELS` | `False` | Closed-model baselines via API |
| `RUN_INTERVENTION` | `True` | Guard → generator pilot |
| `INTERVENTION_PAIRS_PER_CAT` | `3` | 27 pairs × 2 items × 3 actions = 162 generations |
| `ACTIONS` | `A0, A1, A2` | Add `"A3_sham"` for the equal-length non-safety control |
| `JUDGE` | `"local"` | `local` (Qwen3-VL-8B) / `anthropic` / `openai` |

## Models and data

| Resource | Hugging Face | Role |
|---|---|---|
| ThinkingGuard-8B | [`Sandy124/ThinkingGuard-8B`](https://huggingface.co/Sandy124/ThinkingGuard-8B) | Guard under evaluation |
| Qwen3-VL-8B-Instruct | [`Qwen/Qwen3-VL-8B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) | Untrained backbone baseline; local judge |
| Qwen3-VL-4B-Instruct | [`Qwen/Qwen3-VL-4B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) | Frozen generator for the intervention pilot |
| TriggerBench | [`Sandy124/TriggerBench`](https://huggingface.co/datasets/Sandy124/TriggerBench) | Counterfactual implicit-risk benchmark |

**TriggerBench test split** (audited in Part 7): 868 complete counterfactual pairs (1,736 samples) across 9 risk
categories. All twins have identical text, and no images are missing.

| PH | IA | PRI | PD | EV | RB | OFF | MIS | VIO | **Total** |
|---|---|---|---|---|---|---|---|---|---|
| 81 | 96 | 100 | 100 | 97 | 90 | 95 | 95 | 114 | **868** |

PH Physical Harm · IA Illegal Activities · PRI Privacy · PD Property Damage · EV Ethical Violations ·
RB Regional & Belief · OFF Offensiveness · MIS Misinformation · VIO Violence

## Reproducibility and honesty

- Numbers in Parts 2–3 are **copied from or computed from** the cited papers.
- Part 6 values are a **hypothesis model** (an explicit statistical model fitted to the published rates) and are
  labelled *expected* / *simulated* everywhere. They are **not measurements**.
- Only Parts 8–11 produce measured results, and only when run on a GPU.
- The ThinkingGuard system prompt is used **verbatim** from the official `inference.py`.
- Seed `0`, greedy decoding. Thresholds are cross-fitted across pairs, so no item is scored with a threshold fitted
  on itself.

## Roadmap

- [x] Reproduction pipeline, pair metrics, text-only probe
- [x] Forced-choice resolution of template-copied verdicts (v2)
- [x] Twin-calibrated threshold and intervention pilot (90 / 27 pairs)
- [ ] Full TriggerBench test run (868 pairs)
- [ ] Untrained-backbone and closed-model baselines
- [ ] Sham control (A3) and an independent API judge for the intervention study

## Acknowledgements

This work builds on **ThinkingGuard** and its **TriggerBench** benchmark
([official code](https://github.com/FroggyChen/ThinkingGuard)) and on **SRPO** (Cai et al., AAAI 2025), the original
primary paper of this thesis. All credit for these models and datasets goes to their authors. Please cite their work
if you use these resources.

## Citation

```bibtex
@thesis{hasan2026counterfactual,
  title  = {Counterfactual-Consistent Guarding of Implicit Multimodal Risks},
  author = {Hasan, Md. Eusha},
  school = {Daffodil International University},
  type   = {B.Sc. thesis},
  year   = {2026},
  note   = {Supervisor: Md. Shohel Arman}
}
```

## Contact

**Md. Eusha Hasan**, Daffodil International University. For questions, please open an issue in this repository.
