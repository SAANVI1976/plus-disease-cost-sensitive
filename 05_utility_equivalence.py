"""Check, on every held-out prediction, that the expected-utility decision from the utility matrix
equals the threshold rule p > 1/(2+x). Disagreements can only be exact ties (p == 1/(2+x))."""
import os, pickle
import numpy as np
from config import WORK_DIR

tot = agree = ties = 0
for f in ["cv_results.pkl", "cv_results_dl.pkl"]:
    R = pickle.load(open(os.path.join(WORK_DIR, f), "rb"))
    for n in R["NAMES"]:
        p = R["oof"][(n, 1.0)].ravel()
        for x in [0, 1, 2, 3]:
            U = np.array([[1.0, -x], [0.0, 1.0]])           # rows: true Plus / not Plus; columns: predicted
            EU = np.stack([p, 1 - p], 1) @ U                 # expected utility of predicting Plus / not Plus
            d_util = EU[:, 0] > EU[:, 1]
            d_thr = p > 1 / (2 + x)
            diff = d_util != d_thr
            tot += p.size; agree += int((~diff).sum()); ties += int(np.isclose(p[diff], 1 / (2 + x)).sum())
print(f"predictions: {tot}; agree: {agree} ({agree / tot * 100:.2f}%); disagreements: {tot - agree}, of which exact ties: {ties}")
