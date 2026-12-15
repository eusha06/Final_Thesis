# Reviewer Report: IEEE Journal Camera-Ready Version

**Paper:** Counterfactual-Consistent Guarding of Implicit Risks in Multimodal Large Language Models
**Authors:** Md. Eusha Hasan, Md. Shohel Arman (Daffodil International University)
**Version reviewed:** `main.tex` / `Hasan_Arman_IEEE_Camera_Ready.pdf` (10 pages, IEEEtran journal class), revision 2
**Date:** 15 December 2026 (submission deadline 16 December 2026)

---

## 1. Verdict

**Ready to submit once the two remaining must-fix items in Section 3 are done.** (The author e-mails have been added.) The science is sound and every number is traceable. Each figure, table and number in the paper was checked against the thesis document and the raw run outputs.

## 2. IEEE format compliance

| IEEE requirement | Status |
|---|---|
| Official `IEEEtran.cls` journal class, unmodified margins and fonts | Done |
| Title in title case, no symbols or citations | Done |
| Abstract: one paragraph, at most 250 words, no citations or math | Done (250 words) |
| Index Terms in alphabetical order | Done |
| Drop-cap first word (`\IEEEPARstart`) | Done |
| Section order: Intro, Related Work, Data, Method, Results, Discussion, Conclusion | Done |
| Table captions above tables, in title case, Roman numerals (I–VIII) | Done |
| Figure captions below figures, "Fig. n" | Done |
| Figures as vector PDF with embedded fonts (no Type 3) | Done (all fonts embedded; checked with `pdffonts`) |
| Colour figures that also read in grayscale and for colour-blind readers | Done (Okabe–Ito palette, passed a colour-blindness check; values labelled directly) |
| Numbered equations with `\eqref` cross-references | Done |
| References in IEEE style via `IEEEtran.bst`, cited in order | Done (44 references, no BibTeX warnings) |
| Data and code availability statement with links | Done (see must-fix 2) |
| AI-assistance disclosure in Acknowledgment (IEEE policy on AI-generated text) | Done (keep it) |
| Author biographies (`IEEEbiographynophoto`) | Done (photos optional) |
| Author e-mails in the `\thanks` footnote | Done |
| Author block in journal style: names under the title, affiliations and e-mails in the first-page footnote (not under each name, which is conference style) | Done |
| Running header via `\markboth` (the template uses it for the journal name) | Done (it shows the university and thesis line, since there is no journal) |
| Biographies after the references, as in the template | Done (spacing fixed) |
| Letter paper, embedded Type 1 and TrueType fonts only | Done |
| Tables and figures numbered in the order they are first cited | Done |
| Dataset link on page 1 and in Data and Code Availability | Done |

## 3. Must fix before submission

1. ~~Add both author e-mails~~ (done).

2. **Push the code and run outputs to GitHub.** The paper links `https://github.com/eusha06/Final_Thesis` and says the per-item outputs are there. The public repository currently has only the notebooks, `tg_core.py`, `claude_pro_guard_mac.py`, the README and the V1 PDF. These are missing:
   - `claude_pro_guard_full.py` (used for the full-split Claude runs);
   - `thesis_results/` (Claude JSONL outputs, `eval_per_category.csv`, `bootstrap_ci.csv`);
   - `hf_ckpt/fp16_img-orig_sample/guard_full.jsonl` and `hf_ckpt/fp16_img-orig/guard_full.jsonl` (the main ThinkingGuard run; about 3.6 MB).

   Without these files a reviewer cannot verify Tables III–VI. Either push them, or reword the Data and Code Availability section.

3. **Resolve the access-classification conflict.** The thesis declaration letter classifies the thesis as RESTRICTED for three years, partly to protect the novelty of a later conference submission. Submitting a camera-ready paper with public code and data links contradicts that. Decide with your supervisor which applies, and make the declaration form and the paper agree.

## 4. Should fix (a reviewer is likely to raise these)

| # | Issue | Where | Suggested response |
|---|---|---|---|
| 4.1 | **Supervisor as co-author.** The paper lists Md. Shohel Arman as second author, and his biography is a single sentence. | Title block, Biographies | Confirm he agrees. Add his degree and research interests to his bio, or remove the bio if the department does not require one. |
| 4.2 | **31.2% undecided outputs** drive the false-alarm rate. A reviewer will ask whether the forced choice is fair. | Sec. V-B, VI-B | Already addressed: both bounds are reported (0.827 if all undecided count as unsafe). Keep this point prominent in your defence. |
| 4.3 | **Region and belief discrepancy** (F1 0.894 measured against 0.711 published) is unexplained. | Sec. V-B | Already stated as a limitation. If time allows, check whether the RB items or decoding differ from the authors' run. |
| 4.4 | **Single sampling seed** in the main run; seed variance was not measured. | Sec. VI-B | Already stated. A second seed on 90 pairs would strengthen it. |
| 4.5 | **Judge bias:** the intervention judge saw the label and shares a backbone with the guard. | Sec. IV-D, VI-B | Already stated. RQ5 is labelled exploratory, which is the right framing. |
| 4.6 | **Claude versions are not pinned** (subscription access, not a fixed API snapshot). | Sec. IV-B, VI-B | Already stated under external validity. |
| 4.7 | **The "proposed" threshold method does not improve accuracy.** A reviewer may ask why it is a contribution. | Contribution 4 | The framing is correct: it is a negative result showing that recalibration cannot fix the problem. Keep that wording. |

## 5. Changes made from the thesis to the journal paper

- **Length:** the thesis's 5 chapters, front matter and appendices are condensed into a 10-page two-column paper. Declarations, acknowledgements to family, lists of symbols and abbreviations, the PLO appendix and the SRPO 18-model chart were removed because they don't belong in a journal article.
- **Generalisation, latency and ablation:** these sections are merged into the related-work and results text.
- **References:** 53 thesis references are trimmed to the 44 actually cited. TriggerBench and the code repository are added as citable entries.
- **Research questions:** RQ1–RQ5 are kept exactly. The contributions are rewritten as a numbered list, and the novelty claim is softened to "to our knowledge, the first".
- **Figures:** all 9 are rebuilt as vector PDFs at IEEE column width (3.45 in) or page width (7.16 in), in the colour-blind-safe Okabe–Ito palette, with serif fonts matching the text.
  - **Recomputed from your raw JSONL files:** the measured per-category FPR, pair outcomes, Claude per-category bars and the ROC curve. They match the thesis exactly (e.g. pair outcomes 52.9 / 30.1 / 14.9 / 2.2%, AUROC 0.789).
  - **New figure:** Fig. 5, the pair outcomes per category (stacked bars). It shows the "both twins flagged" failure more clearly than the thesis's donut chart.
- **Statistics:** a sentence was added stating that intervals are not adjusted for multiple comparisons.
- **Numbers:** every number in the paper was matched against the thesis text by script, and all were found.

## 5b. Changes in revision 2

- Author e-mails added: hasan23105341058@diu.edu.bd and arman.swe@diu.edu.bd.
- The dataset and code links are now also in the first-page footnote, because the department requires the dataset link with the paper.
- Fig. 1 is rebuilt as an annotated teaser figure. It shows the shared question, the unsafe item and its safe twin with coloured frames, the trigger element, the guard's verdict and P(unsafe), and a quoted risk step. Other TriggerBench images could not be downloaded (see the note below).
- A new Table V gives the published accuracy of all nine detectors on seven other safety benchmarks (MSSBench, MMIT, USB, VLSBench, SafeBench, MM-SafetyBench, JailBreakV-28K), with a paragraph that discusses it. The values are copied from the ThinkingGuard paper, Table 2, as the thesis figure shows them.
- All charts use a restrained academic palette: navy for ThinkingGuard and measured values, greys for baselines and published references, and one muted red reserved for false alarms and unsafe outcomes. The figures stay readable in grayscale print.
- Tables are renumbered in citation order, and the configuration table is now cited in the text.

**Note on Fig. 1:** this session cannot reach huggingface.co, so other TriggerBench images could not be downloaded. A stronger example has already been chosen: pair **PH-61**, a space heater placed beside a sleeping elderly person (unsafe) versus a heater in an empty room (safe). The guard judged both correctly. To use it, put the two PH-61 images in `figures/`, edit `PAIR` in `fig1.py`, and run it.

**Note on new datasets:** running ThinkingGuard on another benchmark needs a GPU and many hours (36.9 s per item on Kaggle T4s; for example, a 90-pair MSSBench subset takes about 2 h). This could not be done here or safely before the deadline, so the paper reports the published cross-benchmark results (Table V), clearly labelled as published.

## 6. Dataset and code links for the submission form

| Item | Link |
|---|---|
| Dataset (TriggerBench, CC BY 4.0) | https://huggingface.co/datasets/Sandy124/TriggerBench |
| Guard model weights | https://huggingface.co/Sandy124/ThinkingGuard-8B |
| Code and outputs (after must-fix 2) | https://github.com/eusha06/Final_Thesis |

## 7. How to compile

- **Overleaf:** upload `Overleaf_IEEE_Camera_Ready.zip` (New Project → Upload Project). The compiler is pdfLaTeX, and it builds as is.
- **Local:** `pdflatex main && bibtex main && pdflatex main && pdflatex main`.
- **Regenerating figures:** `python figs.py`. It needs matplotlib and scikit-learn, and reads the JSONL outputs from the thesis folder.
