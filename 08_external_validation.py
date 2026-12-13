"""External test on the Ostrava (Czech) dataset, which is never used for training or thresholds.

Download from figshare (doi:10.6084/m9.figshare.24565819, CC0): images_stack_without_captions.zip,
extracted into data/czech/images/. Labels are read from each file name, e.g.
  001_F_GA26_BW800_PA36.0_DG0_PF2_D1_S01_1.jpg   (PF: 0 = normal, 1 = pre-plus, 2 = plus; D = camera)

Steps: sample all plus images and up to 10 random images per other infant; measure vessel and
ResNet-50 features; refit every model on all FARFUM-RoP images; apply the same decision rules.
Usage: python 08_external_validation.py          (everything)
       python 08_external_validation.py --reuse  (only re-evaluate saved predictions)
"""
import os, re, sys, glob, pickle, warnings
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from config import WORK_DIR, RESULTS_DIR, CZECH_DIR, VESSEL, NAMES, fit_predict, utility_threshold

warnings.filterwarnings("ignore")
PAT = re.compile(r"(\d{3})_([MF])_GA(\d+)_BW(\d+)_PA([\d.]+)_DG(\d+)_PF(\d)_D(\d)_S(\d+)_(\d+)\.jpg$")
PROBS = os.path.join(WORK_DIR, "czech_probs.pkl")
SAMPLE = os.path.join(WORK_DIR, "czech_sample.csv")


def prepare_and_predict():
    from joblib import Parallel, delayed
    import ropfeat
    rows = []
    for path in glob.glob(os.path.join(CZECH_DIR, "images", "**", "*.jpg"), recursive=True):
        m = PAT.search(os.path.basename(path))
        if m:
            rows.append(dict(path=path, patient=int(m.group(1)), PF=int(m.group(7)),
                             device=int(m.group(8)), series=int(m.group(9))))
    cz = pd.DataFrame(rows)
    cz["file"] = cz.path.map(os.path.basename)
    listed = os.path.join(RESULTS_DIR, "czech_external_sample.csv")
    if os.path.exists(listed):
        # the exact 2,414 images used in the paper
        keep = pd.read_csv(listed)["file"]
        s = cz.set_index("file").loc[keep].reset_index()
    else:
        pos = cz[cz.PF == 2]
        srt = cz.sort_values("file")
        neg = srt[srt.PF == 0].sample(frac=1, random_state=0).groupby("patient").head(10)
        s = pd.concat([pos, neg]).sort_values(["patient", "series"]).reset_index(drop=True)
    s.to_csv(SAMPLE, index=False)
    print(len(s), "images,", s.patient.nunique(), "infants,", s[s.PF == 2].patient.nunique(), "with plus disease")

    Xv = pd.DataFrame(Parallel(n_jobs=2, batch_size=8)(delayed(ropfeat.feats)(p) for p in s.path))
    Xv.to_csv(os.path.join(WORK_DIR, "czech_features.csv"), index=False)
    from importlib import import_module
    E = import_module("03_deep_features").embed(s.path.tolist())
    np.save(os.path.join(WORK_DIR, "emb_czech.npy"), E)

    meta = pd.read_csv(os.path.join(WORK_DIR, "meta.csv")); y = meta.plus.values
    feats = {"vessel": (pd.read_csv(os.path.join(WORK_DIR, "features.csv"))[VESSEL].values, Xv[VESSEL].values, False),
             "deep": (np.load(os.path.join(WORK_DIR, "emb_rop.npy")), E, True)}
    probs = {}
    for fs, (Xtr, Xte, deep) in feats.items():
        for n in NAMES:
            for w in ([1.0] if n == "Nearest neighbors" else [1.0, 2.0, 3.0, 4.0]):
                probs[(fs, n, w)] = fit_predict(n, w, Xtr, y, Xte, deep)
    pickle.dump(probs, open(PROBS, "wb"))


def evaluate():
    probs = pickle.load(open(PROBS, "rb"))
    s = pd.read_csv(SAMPLE)
    yc = (s.PF == 2).astype(int).values; pc = s.patient.values
    infants = np.unique(pc); pidx = {p: np.where(pc == p)[0] for p in infants}
    truth = np.array([yc[pidx[p]].any() for p in infants])
    y = pd.read_csv(os.path.join(WORK_DIR, "meta.csv")).plus.values

    def score(pr):
        sens = (pr & (yc == 1)).sum() / (yc == 1).sum(); spec = (~pr & (yc == 0)).sum() / (yc == 0).sum()
        flag = np.array([pr[pidx[q]].any() for q in infants])
        return sens, spec, int((flag & truth).sum()), int((flag & ~truth).sum())

    rows = []
    for fs, cv in [("vessel", "cv_results.pkl"), ("deep", "cv_results_dl.pkl")]:
        R = pickle.load(open(os.path.join(WORK_DIR, cv), "rb"))
        for n in NAMES:
            p0 = probs[(fs, n, 1.0)]
            # tuned threshold: highest cutoff keeping >= 95% of FARFUM-RoP Plus images in the
            # cross-validated predictions (averaged over repeats); no Czech data is used
            oo = np.nanmean(R["oof"][(n, 1.0)], 0); pos = np.sort(oo[y == 1])
            t95 = pos[int(np.floor(0.05 * len(pos)))]
            auc = roc_auc_score(yc, p0)
            auc_inf = [roc_auc_score(np.r_[np.ones(len(pidx[q])), np.zeros((yc == 0).sum())],
                                     np.r_[p0[pidx[q]], p0[yc == 0]]) for q in infants[truth]]
            rules = [("No penalty", 0.5, p0 >= 0.5)]
            rules += [(f"Utility matrix x={x}", utility_threshold(x), p0 > utility_threshold(x)) for x in [1, 2, 3]]
            if n != "Nearest neighbors":
                rules += [(f"Weighted training x={x}", 0.5, probs[(fs, n, 1.0 + x)] >= 0.5) for x in [1, 2, 3]]
            rules.append(("Tuned on FARFUM for 95% sensitivity", t95, p0 >= t95))
            for rule, t, pr in rules:
                se, sp, pf, nf = score(pr)
                rows.append(dict(features=fs, model=n, rule=rule, threshold=round(t, 4), sensitivity=se,
                                 specificity=sp, plus_infants_flagged=f"{pf}/{truth.sum()}",
                                 other_infants_flagged=f"{nf}/{(~truth).sum()}", auc=auc,
                                 auc_per_plus_infant=" / ".join(f"{a:.2f}" for a in auc_inf)))
    ext = pd.DataFrame(rows)
    ext.round(3).to_csv(os.path.join(RESULTS_DIR, "external_czech_results.csv"), index=False)
    print("saved external_czech_results.csv")


if __name__ == "__main__":
    if "--reuse" not in sys.argv:
        prepare_and_predict()
    evaluate()
