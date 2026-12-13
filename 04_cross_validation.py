"""Infant-grouped cross-validation on FARFUM-RoP.

Usage: python 04_cross_validation.py vessel   (writes work/cv_results.pkl)
       python 04_cross_validation.py deep     (writes work/cv_results_dl.pkl)

5-fold StratifiedGroupKFold (grouped by infant), repeated 5 times. For every model and positive-class
weight 1 + x it stores the held-out probability of every image. Within each training set, a 4-fold
inner cross-validation (also grouped by infant) picks the highest threshold that keeps at least 95%
of the inner Plus images; that threshold is stored for the held-out images.
"""
import os, sys, time, pickle, warnings
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from config import WORK_DIR, VESSEL, NAMES, WEIGHTS, REPEATS, TARGET_SENS, fit_predict

warnings.filterwarnings("ignore")
which = sys.argv[1] if len(sys.argv) > 1 else "vessel"
deep = which == "deep"
meta = pd.read_csv(os.path.join(WORK_DIR, "meta.csv"))
X = np.load(os.path.join(WORK_DIR, "emb_rop.npy")) if deep else pd.read_csv(os.path.join(WORK_DIR, "features.csv"))[VESSEL].values
y = meta.plus.values
grp = meta.patient.values

oof = {(n, w): np.full((REPEATS, len(y)), np.nan) for n in NAMES for w in WEIGHTS}
tuned_thr = {n: np.full((REPEATS, len(y)), np.nan) for n in NAMES}
t0 = time.time()
for r in range(REPEATS):
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=r)
    for tr, te in outer.split(X, y, grp):
        for n in NAMES:
            for w in WEIGHTS:
                if n == "Nearest neighbors" and w != 1.0:
                    continue   # k-nearest neighbours cannot be weighted
                oof[(n, w)][r, te] = fit_predict(n, w, X[tr], y[tr], X[te], deep)
            inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=100 + r)
            ip = np.full(len(tr), np.nan)
            for itr, ite in inner.split(X[tr], y[tr], grp[tr]):
                ip[ite] = fit_predict(n, 1.0, X[tr][itr], y[tr][itr], X[tr][ite], deep)
            pos = np.sort(ip[y[tr] == 1])
            tuned_thr[n][r, te] = pos[int(np.floor((1 - TARGET_SENS) * len(pos)))]
    print("repeat", r, "done", f"{time.time() - t0:.0f} s", flush=True)

out = "cv_results_dl.pkl" if deep else "cv_results.pkl"
pickle.dump({"oof": oof, "tuned_thr": tuned_thr, "NAMES": NAMES, "WEIGHTS": WEIGHTS},
            open(os.path.join(WORK_DIR, out), "wb"))
print("saved", out)
