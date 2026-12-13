"""Measure the vessel features of every FARFUM-RoP image (work/features.csv)."""
import os, time
import pandas as pd
from joblib import Parallel, delayed
from config import WORK_DIR
import ropfeat

meta = pd.read_csv(os.path.join(WORK_DIR, "meta.csv"))
t = time.time()
rows = Parallel(n_jobs=2, batch_size=8)(delayed(ropfeat.feats)(p) for p in meta.path)
X = pd.DataFrame(rows)
X.insert(0, "img", meta.img)
X.to_csv(os.path.join(WORK_DIR, "features.csv"), index=False)
print(X.shape, f"{time.time() - t:.0f} s;", int(X.isna().any(axis=1).sum()), "images without a qualifying segment")
