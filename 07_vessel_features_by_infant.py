"""Compare tortuosity and width of the 10 longest vessel segments between infants with and without a
Plus image (median per infant; two-sided Mann-Whitney U test)."""
import os
import pandas as pd
from scipy.stats import mannwhitneyu
from config import WORK_DIR, RESULTS_DIR

meta = pd.read_csv(os.path.join(WORK_DIR, "meta.csv"))
X = pd.read_csv(os.path.join(WORK_DIR, "features.csv"))
d = meta[["patient", "plus"]].join(X[["tort_top10", "width_top10"]])
b = d.groupby("patient").agg(plus=("plus", "max"), tortuosity=("tort_top10", "median"), width=("width_top10", "median"))
b.to_csv(os.path.join(RESULTS_DIR, "vessel_features_by_infant.csv"))
for f in ["tortuosity", "width"]:
    p = mannwhitneyu(b[f][b.plus == 1], b[f][b.plus == 0]).pvalue
    print(f"{f}: Plus infants {b[f][b.plus == 1].median():.3f} vs others {b[f][b.plus == 0].median():.3f}; p = {p:.2g} "
          f"({int(b.plus.sum())} vs {int((b.plus == 0).sum())} infants)")
