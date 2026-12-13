"""Sensitivity, specificity, accuracy and AUC for every model and decision rule, with 95% confidence
intervals from 1,000 bootstrap resamples of infants, and infant-level screening results.
Writes results/rop_results_both_feature_sets.csv.

Decision rules (p = predicted probability of Plus):
  No penalty:              p >= 0.5
  Utility matrix, x:       p > 1/(2+x)   (the expected-utility decision, see 05_utility_equivalence.py)
  Weighted training, x:    model trained with Plus weighted 1 + x, then p >= 0.5
  Tuned threshold:         p >= threshold chosen on inner folds for 95% sensitivity
"""
import os, pickle
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from config import WORK_DIR, RESULTS_DIR, NAMES, utility_threshold

meta = pd.read_csv(os.path.join(WORK_DIR, "meta.csv"))
y = meta.plus.values
pats = meta.patient.values
infants = np.unique(pats)
pidx = {p: np.where(pats == p)[0] for p in infants}
rng = np.random.default_rng(0)
boots = [np.concatenate([pidx[p] for p in rng.choice(infants, len(infants), replace=True)]) for _ in range(1000)]


def decide(P, T, strict):
    return P > T if strict else P >= T


def metrics(P, T, idx, strict):
    yy = y[idx]; out = []
    for r in range(P.shape[0]):
        t = T[r, idx] if np.ndim(T) else T
        pr = decide(P[r, idx], t, strict)
        tp = (pr & (yy == 1)).sum(); fn = (~pr & (yy == 1)).sum()
        tn = (~pr & (yy == 0)).sum(); fp = (pr & (yy == 0)).sum()
        out.append((tp / (tp + fn), tn / (tn + fp), (tp + tn) / len(yy)))
    return np.mean(out, 0)


def infant_level(P, T, strict):
    """Share of Plus infants, and of non-Plus infants, with at least one image predicted Plus."""
    truth = np.array([y[pidx[p]].any() for p in infants]); out = []
    for r in range(P.shape[0]):
        t = T[r] if np.ndim(T) else np.full(len(y), T)
        flag = np.array([decide(P[r, pidx[p]], t[pidx[p]], strict).any() for p in infants])
        out.append(((flag & truth).sum() / truth.sum(), (flag & ~truth).sum() / (~truth).sum()))
    return np.mean(out, 0)


def summarize(path, label):
    R = pickle.load(open(os.path.join(WORK_DIR, path), "rb"))
    oof, tthr = R["oof"], R["tuned_thr"]
    rows = []
    for n in NAMES:
        rules = {"No penalty (threshold 0.5)": (oof[(n, 1.0)], 0.5, False)}
        for x in [1, 2, 3]:
            rules[f"Utility matrix x={x} (threshold 1/{2 + x})"] = (oof[(n, 1.0)], utility_threshold(x), True)
        if n != "Nearest neighbors":
            for x in [1, 2, 3]:
                rules[f"Weighted training x={x}"] = (oof[(n, 1.0 + x)], 0.5, False)
        rules["Threshold tuned on inner folds (95% sens. target)"] = (oof[(n, 1.0)], tthr[n], False)
        for rule, (P, T, strict) in rules.items():
            se, sp, ac = metrics(P, T, np.arange(len(y)), strict)
            bs = np.array([metrics(P, T, b, strict) for b in boots])
            lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
            plus_flagged, nonplus_flagged = infant_level(P, T, strict)
            auc = np.mean([roc_auc_score(y, P[r]) for r in range(P.shape[0])])
            rows.append(dict(features=label, model=n, rule=rule, accuracy=ac, sensitivity=se, sens_lo=lo[0],
                             sens_hi=hi[0], specificity=sp, spec_lo=lo[1], spec_hi=hi[1], auc=auc,
                             plus_infants_flagged=plus_flagged, nonplus_infants_flagged=nonplus_flagged))
        print(label, n, "done", flush=True)
    return pd.DataFrame(rows)


both = pd.concat([summarize("cv_results.pkl", "Vessel measurements"),
                  summarize("cv_results_dl.pkl", "ResNet-50 (deep)")])
both.round(3).to_csv(os.path.join(RESULTS_DIR, "rop_results_both_feature_sets.csv"), index=False)
print("saved rop_results_both_feature_sets.csv")
