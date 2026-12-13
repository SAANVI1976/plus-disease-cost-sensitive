"""Draw the paper's figures into results/ from the saved predictions (vessel features).

Figure 1  sample_images.png            one Normal, one Pre-Plus and two Plus images
Figure 2  probability_histograms.png   actual-class probabilities, no penalty (first repeat)
Figure 3  penalty_trends.png           sensitivity and specificity by penalty x
Figure 4  tradeoff_roc.png             ROC curves with every decision rule marked
Figure 5  vessel_features_by_baby.png  tortuosity and width of the 10 longest vessels, per infant
"""
import os, pickle
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.metrics import roc_curve, roc_auc_score
from scipy.stats import mannwhitneyu
from config import WORK_DIR, RESULTS_DIR, utility_threshold

plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})
OUT = lambda f: os.path.join(RESULTS_DIR, f)
meta = pd.read_csv(os.path.join(WORK_DIR, "meta.csv"))
y = meta.plus.values.astype(bool)
R = pickle.load(open(os.path.join(WORK_DIR, "cv_results.pkl"), "rb"))
oof, tthr = R["oof"], R["tuned_thr"]
TOP = ["Support vector machine", "Random forest", "Gradient boosted trees"]
C_PLUS, C_NEG = "#DD8452", "#4C72B0"


def rates(P, T, strict=False):
    s, sp = [], []
    for r in range(P.shape[0]):
        t = T[r] if np.ndim(T) else T
        pr = P[r] > t if strict else P[r] >= t
        s.append((pr & y).sum() / y.sum()); sp.append((~pr & ~y).sum() / (~y).sum())
    return np.mean(s), np.mean(sp)


# Figure 1: sample images (one infant each)
picks = [("patient20", "a7368fd5-bbf4-4bf8-a6ca-44cf10a74cf9.1", "Normal"),
         ("patient52", "20b2fbbe-b61f-4f29-912e-9c16af19db5b.11", "Pre-Plus"),
         ("patient04", "e27d7aa4-bf01-462d-a0c7-ade576b536dc.1", "Plus"),
         ("patient16", "4a2eb56c-f1f9-49cc-b283-7c7c1b85c82a.17", "Plus")]
fig, axs = plt.subplots(1, 4, figsize=(7.2, 1.75))
for ax, (p, img, name), L in zip(axs, picks, "abcd"):
    ax.imshow(Image.open(meta.path[(meta.patient == p) & (meta.img == img)].iloc[0]))
    ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]
    ax.set_title(f"({L}) {name}", loc="left")
fig.subplots_adjust(wspace=0.04); fig.savefig(OUT("sample_images.png"), dpi=250); plt.close(fig)

# Figure 2: probability histograms
bins = np.linspace(0, 1, 6); labels = ["0–0.2", "0.2–0.4", "0.4–0.6", "0.6–0.8", "0.8–1.0"]
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=True)
for ax, n, L in zip(axs, TOP, "abc"):
    p = oof[(n, 1.0)][0]; ac = np.where(y, p, 1 - p)
    hn = np.histogram(ac[~y], bins)[0] / (~y).sum() * 100; hp = np.histogram(ac[y], bins)[0] / y.sum() * 100
    xx = np.arange(5)
    ax.bar(xx - 0.2, hn, 0.4, color=C_NEG, label="Not Plus")
    ax.bar(xx + 0.2, hp, 0.4, color=C_PLUS, hatch="///", edgecolor="white", linewidth=0, label="Plus")
    ax.set_xticks(xx); ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_title(f"({L}) {n}", loc="left"); ax.set_xlabel("Actual-class probability")
axs[0].set_ylabel("Images in class (%)"); axs[0].legend(loc="upper left", frameon=False)
fig.savefig(OUT("probability_histograms.png")); plt.close(fig)

# Figure 3: sensitivity and specificity by penalty (utility matrix)
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.3), sharey=True)
for ax, n, L in zip(axs, TOP, "abc"):
    sv = [rates(oof[(n, 1.0)], 0.5)] + [rates(oof[(n, 1.0)], utility_threshold(x), strict=True) for x in [1, 2, 3]]
    ax.plot(range(4), [a for a, b in sv], "-o", color=C_PLUS, ms=4, label="Sensitivity")
    ax.plot(range(4), [b for a, b in sv], "--s", color=C_NEG, ms=4, label="Specificity")
    ax.set_xticks(range(4)); ax.set_xlabel("Penalty x"); ax.set_title(f"({L}) {n}", loc="left"); ax.margins(0.08)
axs[0].set_ylabel("Proportion"); axs[0].set_ylim(0.45, 1.0); axs[0].legend(loc="center right", frameon=False)
fig.savefig(OUT("penalty_trends.png")); plt.close(fig)

# Figure 4: trade-off (ROC) curves with each decision rule
CU, CW, CT = "#0072B2", "#D55E00", "#222222"
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.9), sharey=True)
for ax, n in zip(axs, ["Random forest", "Support vector machine", "Gradient boosted trees"]):
    fpr, tpr, _ = roc_curve(y, np.nanmean(oof[(n, 1.0)], 0)); ax.plot(fpr, tpr, color="#9A9A9A", lw=1.2)
    u = [rates(oof[(n, 1.0)], 0.5)] + [rates(oof[(n, 1.0)], utility_threshold(x), strict=True) for x in [1, 2, 3]]
    w = [rates(oof[(n, 1.0)], 0.5)] + [rates(oof[(n, 1.0 + x)], 0.5) for x in [1, 2, 3]]
    t = rates(oof[(n, 1.0)], tthr[n])
    ax.plot([1 - b for a, b in u], [a for a, b in u], "-s", color=CU, ms=4, lw=1, label="Utility matrix, x = 0–3")
    ax.plot([1 - b for a, b in w], [a for a, b in w], "--^", color=CW, ms=4, lw=1, label="Weighted training, x = 0–3")
    ax.plot(1 - t[1], t[0], "D", color=CT, ms=5, label="Tuned for 95% sensitivity")
    ax.plot(1 - u[0][1], u[0][0], "o", color="black", mfc="white", ms=5, label="No penalty")
    auc = np.mean([roc_auc_score(y, oof[(n, 1.0)][r]) for r in range(oof[(n, 1.0)].shape[0])])
    ax.set_title(f"{n}\nAUC {auc:.2f}", loc="left"); ax.set_xlim(-0.02, 1.02); ax.set_ylim(0, 1.03)
    ax.set_xlabel("False-positive rate")
axs[0].set_ylabel("Sensitivity\n(Plus images caught)")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.04), fontsize=7, frameon=False)
fig.subplots_adjust(wspace=0.1, bottom=0.32, top=0.82); fig.savefig(OUT("tradeoff_roc.png")); plt.close(fig)

# Figure 5: vessel features per infant
X = pd.read_csv(os.path.join(WORK_DIR, "features.csv"))
b = meta[["patient", "plus"]].join(X[["tort_top10", "width_top10"]]).groupby("patient").agg(
    plus=("plus", "max"), tort=("tort_top10", "median"), width=("width_top10", "median"))
fig, axs = plt.subplots(1, 2, figsize=(5.0, 2.7))
rng = np.random.default_rng(0)
for ax, (f, lab, title) in zip(axs, [("tort", "Tortuosity of 10 longest vessels\n(path / straight distance)", "Plus babies: clearly twistier"),
                                     ("width", "Width of 10 longest vessels\n(pixels)", "Wider only on average")]):
    groups = [b[f][b.plus == 0].values, b[f][b.plus == 1].values]
    for i, (g, c) in enumerate(zip(groups, ["#8A8A8A", "#0072B2"])):
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(g)), g, s=12, color=c, alpha=0.8)
        ax.plot([i - 0.25, i + 0.25], [np.median(g)] * 2, color="black", lw=2)
    p = mannwhitneyu(groups[1], groups[0]).pvalue
    ax.set_xticks([0, 1]); ax.set_xticklabels(["No Plus image", "Has Plus image"]); ax.set_ylabel(lab)
    lo, hi = b[f].min(), b[f].max(); ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.2 * (hi - lo))
    ax.text(0.5, 0.99, f"p = {p:.3f}" if p >= 0.001 else "p < 0.001", transform=ax.transAxes, va="top", ha="center", fontsize=7)
    ax.set_title(title, loc="left")
fig.text(0.5, -0.02, f"n = {int((b.plus == 0).sum())} vs {int(b.plus.sum())} babies (one point per baby)", ha="center", fontsize=7)
fig.subplots_adjust(wspace=0.55); fig.savefig(OUT("vessel_features_by_baby.png")); plt.close(fig)
print("figures saved in", RESULTS_DIR)
