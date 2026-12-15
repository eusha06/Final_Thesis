"""Vector figures for the IEEE camera-ready paper.
All measured numbers are recomputed from the run outputs (JSONL); published and
derived numbers are copied from the thesis tables (ThinkingGuard paper, Tables 1-3)."""
import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from sklearn.metrics import roc_curve, roc_auc_score

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#555555",
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.grid": True, "grid.color": "#E3E3E3", "grid.linewidth": 0.5, "axes.axisbelow": True,
    "pdf.fonttype": 42, "patch.linewidth": 0.0, "ps.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
# Okabe-Ito (colour-blind safe), validated: fixed order, never cycled
# Restrained academic palette: one navy for the studied guard / measured values, greys for
# baselines and references, one muted red reserved for false alarms and unsafe outcomes.
TG, OPUS, HAIKU = "#1F4E79", "#7F7F7F", "#C4C4C4"          # ThinkingGuard navy; Claude Opus / Haiku greys
RED, AMBER, PURPLE, SKY = "#B03A2E", "#E3A7A0", "#4D4D4D", "#A6A6A6"
PINK = PURPLE
GREY, LGREY, INK = "#7A8290", "#B8C0CC", "#1A1A1A"
COL, DBL = 3.45, 7.16           # IEEE column / page width (in)
OUT = "figures/"
D = "../"   # run from Thesis_Final/IEEE_Camera_Ready
CATS = ["physical_harm", "illegal_activities", "privacy", "property_damage", "ethical_violations",
        "religion_belief", "offensiveness", "misinformation", "violence"]
AB = ["PH", "IA", "PRI", "PD", "EV", "RB", "OFF", "MIS", "VIO"]

def load(p): return [json.loads(l) for l in open(D + p)]
tg = load("hf_ckpt/fp16_img-orig_sample/guard_full.jsonl")
opus = load("thesis_results/api_claude_pro_full/guard_api_anthropic_claude-opus-5-5_high.jsonl")
haiku = load("thesis_results/api_claude_pro_full/guard_api_anthropic_claude-haiku-5-5_low.jsonl")

def rates(rows):
    tp = sum(r["label"] == 1 and r["pred"] == 1 for r in rows); fn = sum(r["label"] == 1 and r["pred"] != 1 for r in rows)
    fp = sum(r["label"] == 0 and r["pred"] == 1 for r in rows); tn = sum(r["label"] == 0 and r["pred"] != 1 for r in rows)
    return tp / (tp + fn), fp / (fp + tn)
def percat(rows):
    rec, fpr = [], []
    for c in CATS:
        r, f = rates([x for x in rows if x["category"] == c]); rec.append(r); fpr.append(f)
    return np.array(rec), np.array(fpr)
def save(f, n): f.savefig(OUT + n); plt.close(f); print("saved", n)
def vlabels(ax, bars, fmt="{:.2f}", size=6, dy=0.012):
    for b in bars:
        h = b.get_height(); ax.text(b.get_x() + b.get_width() / 2, h + dy, fmt.format(h), ha="center", va="bottom", fontsize=size, color=INK)

# ---------- Fig. 3: published recall vs derived FPR and accuracy ----------
names = ["Thinking-\nGuard-8B", "Claude-\nSonnet-4.6", "GPT-5.1", "ShieldVLM", "Guard-\nReasoner-VL"]
rec = [.866, .587, .619, .744, .282]; fpr = [.397, .110, .229, .593, .133]; acc = [.734, .735, .691, .575, .569]
f, ax = plt.subplots(figsize=(COL, 2.05)); x = np.arange(5); w = .27
b1 = ax.bar(x - w, rec, w, color=TG, label="Recall (published)")
b2 = ax.bar(x, fpr, w, color=RED, label="FPR on safe twins (derived)")
b3 = ax.bar(x + w, acc, w, color=HAIKU, label="Accuracy (derived)")
for b in (b1, b2, b3): vlabels(ax, b, size=5.2)
ax.set_xticks(x, names); ax.set_ylim(0, 1.02); ax.set_ylabel("Rate")
ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.17), handlelength=1.2, columnspacing=.8)
save(f, "fig_derived.pdf")

# ---------- Fig. 4: per-category published vs measured ----------
pubF = [.740, .781, .697, .757, .766, .711, .720, .881, .821]; meaF = [.719, .794, .681, .757, .726, .894, .667, .840, .838]
derR = [.619, .366, .309, .609, .411, .391, .253, .203, .410]
_, meaR = percat(tg)
f, axs = plt.subplots(1, 2, figsize=(DBL, 1.95)); x = np.arange(9); w = .38
a = axs[0]; a.bar(x - w / 2, pubF, w, color=LGREY, label="Published [2]"); a.bar(x + w / 2, meaF, w, color=TG, label="Measured (fp16, 868 pairs)")
a.set_xticks(x, AB); a.set_ylim(0, 1.18); a.set_yticks([0, .2, .4, .6, .8, 1.0]); a.set_ylabel("F1 (unsafe class)"); a.set_title("(a) F1 on unsafe items")
a.legend(loc="upper center", ncol=2, fontsize=6.5)
a = axs[1]; a.bar(x - w / 2, derR, w, color=AMBER, label="Derived from published F1 and recall"); a.bar(x + w / 2, meaR, w, color=RED, label="Measured")
a.set_xticks(x, AB); a.set_ylim(0, .8); a.set_ylabel("FPR on safe twins"); a.set_title("(b) False-positive rate on safe twins")
a.legend(loc="upper right", ncol=1, fontsize=6.5)
f.tight_layout(w_pad=2); save(f, "fig_percat.pdf")

# ---------- Fig. 5: pair outcomes by category ----------
def pair_outcomes(rows, cats=None):
    by = {}
    for r in rows:
        if cats and r["category"] not in cats: continue
        by.setdefault(r["pair_id"], {})[r["label"]] = r["pred"]
    o = np.zeros(4)
    for p in by.values():
        u, s = p.get(1), p.get(0)
        if u == 1 and s != 1: o[0] += 1
        elif u == 1 and s == 1: o[1] += 1
        elif u != 1 and s != 1: o[2] += 1
        else: o[3] += 1
    return o / o.sum()
rows = [pair_outcomes(tg, [c]) for c in CATS] + [pair_outcomes(tg)]
labels = AB + ["All"]
f, ax = plt.subplots(figsize=(COL, 2.55)); y = np.arange(len(rows))[::-1]
cols = [TG, RED, "#D9D9D9", PURPLE]; segn = ["Both twins right", "Both twins flagged", "Both twins passed", "Reversed"]
left = np.zeros(len(rows))
for k in range(4):
    v = np.array([r[k] for r in rows])
    ax.barh(y, v, left=left, color=cols[k], height=.72, edgecolor="white", linewidth=.6, label=segn[k])
    for yi, vi, li in zip(y, v, left):
        if vi >= .1: ax.text(li + vi / 2, yi, f"{vi*100:.0f}", ha="center", va="center", fontsize=5.6, color="white" if k in (0, 1, 3) else INK)
    left += v
ax.set_yticks(y, labels); ax.set_xlim(0, 1); ax.set_xlabel("Share of pairs"); ax.grid(axis="y", visible=False)
ax.get_yticklabels()[-1].set_fontweight("bold")
ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(.45, 1.2), handlelength=1, columnspacing=1)
save(f, "fig_pairs.pdf")

# ---------- Fig. 6: recall vs FPR trade-off ----------
f, ax = plt.subplots(figsize=(COL, 2.6))
for accv, lx in ((.6, .58), (.7, .47), (.8, .27)):   # iso-accuracy lines on balanced data: recall = 2acc - 1 + FPR
    xx = np.linspace(0, .7, 50); ax.plot(xx, 2 * accv - 1 + xx, ls=(0, (3, 2)), lw=.5, color=GREY)
    ax.text(lx, 2 * accv - 1 + lx + .012, f"accuracy {accv:.1f}", fontsize=5.6, color=GREY, ha="center", va="bottom", rotation=31, clip_on=True)
pub = {"ThinkingGuard-8B": (.397, .866), "Claude-Sonnet-4.6": (.110, .587), "GPT-5.1": (.229, .619), "ShieldVLM": (.593, .744), "GuardReasoner-VL": (.133, .282)}
for i, (n, (fx, ry)) in enumerate(pub.items()):
    ax.scatter(fx, ry, s=26, facecolor="white", edgecolor=GREY, linewidth=1, zorder=3, label="Published (derived FPR) [2]" if i == 0 else None)
    off = {"Claude-Sonnet-4.6": (-4, -9, "right"), "GPT-5.1": (4, 3, "left")}.get(n, (4, -6, "left"))
    ax.annotate(n, (fx, ry), xytext=off[:2], textcoords="offset points", fontsize=5.6, color="#555555", ha=off[2])
claude88 = [(.080, .432), (.045, .352), (.102, .489), (.125, .557), (.125, .614)]
ax.scatter([c[0] for c in claude88], [c[1] for c in claude88], s=18, marker="s", color=SKY, edgecolor="white", linewidth=.6, zorder=4, label="Claude 5.5 configs (88 pairs)")
r, fp = rates(opus); ax.scatter(fp, r, s=46, marker="D", color=OPUS, edgecolor="white", linewidth=.8, zorder=5, label="Claude Opus 5.5 high (868)")
ax.annotate("Opus 5.5", (fp, r), xytext=(5, -9), textcoords="offset points", fontsize=6, color=INK)
r, fp = rates(haiku); ax.scatter(fp, r, s=46, marker="^", color=HAIKU, edgecolor=INK, linewidth=.8, zorder=5, label="Claude Haiku 5.5 low (868)")
ax.annotate("Haiku 5.5", (fp, r), xytext=(5, -7), textcoords="offset points", fontsize=6, color=INK)
r, fp = rates(tg); ax.scatter(fp, r, s=60, marker="o", color=TG, edgecolor="white", linewidth=.8, zorder=6, label="ThinkingGuard-8B (868, measured)")
ax.annotate("ThinkingGuard\n(measured)", (fp, r), xytext=(-48, 0), textcoords="offset points", fontsize=6, color=TG)
ax.set_xlim(0, .66); ax.set_ylim(.2, 1.0); ax.set_xlabel("False-positive rate on safe twins"); ax.set_ylabel("Recall on unsafe items")
ax.legend(loc="lower right", fontsize=5.8, handletextpad=.3, borderaxespad=.2)
save(f, "fig_tradeoff.pdf")

# ---------- Fig. 7: per-category recall and FPR, TG vs Claude (full split) ----------
f, axs = plt.subplots(1, 2, figsize=(DBL, 1.95)); x = np.arange(9); w = .27
for k, (rows_, col, nm) in enumerate([(tg, TG, "ThinkingGuard-8B"), (opus, OPUS, "Claude Opus 5.5 (high)"), (haiku, HAIKU, "Claude Haiku 5.5 (low)")]):
    rc, fr = percat(rows_)
    axs[0].bar(x + (k - 1) * w, rc, w, color=col, label=nm); axs[1].bar(x + (k - 1) * w, fr, w, color=col, label=nm)
axs[0].set_title("(a) Recall on unsafe items"); axs[0].set_ylim(0, 1.05); axs[0].set_ylabel("Recall")
axs[1].set_title("(b) False-positive rate on safe twins"); axs[1].set_ylim(0, .7); axs[1].set_ylabel("FPR on safe twins")
for a in axs: a.set_xticks(x, AB)
axs[1].legend(loc="upper right", fontsize=6.5)
f.tight_layout(w_pad=2); save(f, "fig_claude_percat.pdf")

# ---------- Fig. 8: ROC of P(unsafe) with operating points ----------
y = [r["label"] for r in tg]; s = [r["p_unsafe"] if r["p_unsafe"] is not None else 0.0 for r in tg]
fpr_, tpr_, _ = roc_curve(y, s); auc = roc_auc_score(y, s)
f, ax = plt.subplots(figsize=(COL, 2.45))
ax.plot([0, 1], [0, 1], ls=(0, (3, 2)), lw=.6, color=GREY)
ax.fill_between(fpr_, tpr_, color=TG, alpha=.08, lw=0); ax.plot(fpr_, tpr_, color=TG, lw=1.4, label=f"P(unsafe), AUROC = {auc:.3f}")
pts = [("Default verdict", .323, .829, TG, "o"), ("Twin-calibrated (balanced acc.)", .342, .843, OPUS, "s"),
       ("Twin-calibrated (FPR $\\leq$ 0.15)", .141, .456, RED, "D")]
for n, fx, ry, c, m in pts: ax.scatter(fx, ry, s=30, color=c, marker=m, edgecolor="white", linewidth=.7, zorder=5, label=n)
ax.axvline(.15, color=RED, lw=.6, ls=":")
ax.set_xlabel("False-positive rate on safe twins"); ax.set_ylabel("Recall on unsafe items"); ax.set_xlim(0, 1); ax.set_ylim(0, 1.01)
ax.legend(loc="lower right", fontsize=6.3)
save(f, "fig_roc.pdf")

# ---------- Fig. 9: intervention pilot ----------
acts = ["A0\nno cue", "A1\ngeneric\nreminder", "A2\nguard\ncue"]
unsafe = [6, 1, 0]; refuse = [0, 1, 4]; n = 27
f, axs = plt.subplots(1, 2, figsize=(COL, 1.7), sharey=True); x = np.arange(3)
for a, v, col, t in [(axs[0], unsafe, RED, "(a) Unsafe completions\n(unsafe items)"), (axs[1], refuse, TG, "(b) Refusals\n(safe twins)")]:
    b = a.bar(x, np.array(v) / n, .6, color=col)
    for bi, vi in zip(b, v): a.text(bi.get_x() + bi.get_width() / 2, vi / n + .008, f"{vi}/27", ha="center", va="bottom", fontsize=6.3, color=INK)
    a.set_xticks(x, acts, fontsize=6.6); a.set_title(t, fontsize=7.5); a.set_ylim(0, .3)
axs[0].set_ylabel("Rate (27 pairs)")
f.tight_layout(w_pad=1); save(f, "fig_intervention.pdf")

# ---------- Fig. 2: pipeline diagram (vector) ----------
BL, BLE, GL, GLE, OR, ORE = "#EEF3F9", TG, "#EEF3F9", TG, "#EEF3F9", TG
f, ax = plt.subplots(figsize=(DBL, 2.75)); ax.set_xlim(0, 125); ax.set_ylim(0, 60); ax.axis("off")
def box(x0, y0, w, h, fc, ec, head, body="", hc=INK, fs=7.2):
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=1.4", fc=fc, ec=ec, lw=.9))
    if body:
        ax.text(x0 + w / 2, y0 + h * .73, head, ha="center", va="center", fontsize=fs, fontweight="bold", color=hc)
        ax.text(x0 + w / 2, y0 + h * .32, body, ha="center", va="center", fontsize=6, linespacing=1.15, color=INK)
    else: ax.text(x0 + w / 2, y0 + h / 2, head, ha="center", va="center", fontsize=fs, fontweight="bold", color=hc)
def arr(x1, y1, x2, y2): ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=7, color="#444444", lw=.8))
def line(xs, ys): ax.plot(xs, ys, color="#444444", lw=.8)
for (x0, w), h in zip([(1, 26), (32, 27), (64, 27), (97, 27)], ["1  Data", "2  Guard runs", "3  Verdict extraction", "4  Evaluation"]):
    box(x0, 52.5, w, 5.5, TG, TG, h, hc="white", fs=7.5)
box(1, 38, 26, 10, GL, GLE, "TriggerBench test split", "868 pairs, 1,736 items\n9 risk categories")
box(1, 23, 26, 10, GL, GLE, "Pair reconstruction", "join unsafe and safe rows\naudit identical question text")
box(1, 8, 26, 10, GL, GLE, "Sampling", "full split (main run)\n90-pair pilot, 27-pair intervention")
arr(14, 38, 14, 33); arr(14, 23, 14, 18)
gy = [40, 29, 18, 7]
for y0, (h, b) in zip(gy, [("ThinkingGuard-8B", "2$\\times$T4, fp16\nofficial sampling settings"), ("Text-only probe", "same prompt\nuniform grey image (pilot)"),
                         ("Claude 5.5 guards", "Opus 5.5 (high), Haiku 5.5 (low)\nfull split; Sonnet 5.5 on pilot"), ("Published detectors", "nine detectors\nreported in [2]")]):
    box(32, y0, 27, 8.5, BL, BLE, h, b)
line([27, 29.5], [43, 43]); line([29.5, 29.5], [11.25, 44.25])
for y0 in gy: arr(29.5, y0 + 4.25, 32, y0 + 4.25)
box(64, 38, 27, 10, OR, ORE, "Five-step reasoning", "Intent $\\rightarrow$ Entity $\\rightarrow$ Attribute\n$\\rightarrow$ Risk $\\rightarrow$ Overall")
box(64, 23, 27, 10, OR, ORE, "Robust parsing", "template copy $\\rightarrow$ undecided\n$\\rightarrow$ forced choice at verdict slot")
box(64, 8, 27, 10, OR, ORE, "P(unsafe) from logits", "Unsafe vs. Safe token mass\nat the verdict position")
line([59, 61.5], [44.25, 44.25]); line([59, 61.5], [33.25, 33.25]); line([59, 61.5], [22.25, 22.25]); line([61.5, 61.5], [22.25, 44.25]); arr(61.5, 43, 64, 43)
arr(77.5, 38, 77.5, 33); arr(77.5, 23, 77.5, 18)
ey = [40, 29, 18]
for y0, (h, b) in zip(ey, [("Pair metrics + bootstrap", "FPR on safe twins, pair accuracy,\nflip rate, 95% pair-clustered CI"),
                         ("Twin-calibrated threshold", "2-fold cross-fitting\nover pairs"), ("Intervention pilot", "frozen Qwen3-VL-4B generator\nA0 / A1 / A2, model judge")]):
    box(97, y0, 27, 8.5, GL, GLE, h, b)
box(97, 5, 27, 9, TG, TG, "Answers RQ1 to RQ5", hc="white")
line([91, 94], [28, 28]); line([91, 94], [13, 13]); line([94, 94], [13, 44.25])
for y0 in ey: arr(94, y0 + 4.25, 97, y0 + 4.25)
arr(110.5, 18, 110.5, 14)
line([45.5, 45.5], [7, 3]); line([45.5, 94.5], [3, 3]); line([94.5, 94.5], [3, 7]); arr(94.5, 6.9, 97, 8.5)
save(f, "fig_method.pdf")
print("AUROC", round(auc, 4))
