"""Summarize the blinded visual check of the vessel detector (results/vessel_check_scores_unblinded.csv):
25 images from 25 infants, each scored for major vessels found, false vessels and overall quality,
then compared by class after the labels were revealed."""
import os
import pandas as pd
from scipy.stats import mannwhitneyu
from config import RESULTS_DIR

d = pd.read_csv(os.path.join(RESULTS_DIR, "vessel_check_scores_unblinded.csv"), keep_default_na=False)
print(pd.crosstab(d["class"], d["overall"])[["Good", "Acceptable", "Poor"]])
print(pd.crosstab(d["class"], d["major"]).reindex(columns=["All", "Most", "Few"], fill_value=0))
print(pd.crosstab(d["class"], d["false"]))
ov = d["overall"].map({"Good": 3, "Acceptable": 2, "Poor": 1})
mj = d["major"].map({"All": 3, "Most": 2, "Few": 1})
plus = d["class"] == "Plus"
print("overall, Plus vs other: p = %.3f" % mannwhitneyu(ov[plus], ov[~plus]).pvalue)
print("major vessels, Plus vs other: p = %.3f" % mannwhitneyu(mj[plus], mj[~plus]).pvalue)
