"""Shared paths, feature lists and model definitions.

All files sit in one folder (this repository). By default the datasets are read from data/,
intermediate files go to work/, and result files are written next to the scripts.
Set DATA_DIR, WORK_DIR or RESULTS_DIR to use other folders.
"""
import os
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("DATA_DIR", os.path.join(ROOT, "data"))
WORK_DIR = os.environ.get("WORK_DIR", os.path.join(ROOT, "work"))
RESULTS_DIR = os.environ.get("RESULTS_DIR", ROOT)
for d in (WORK_DIR, RESULTS_DIR):
    os.makedirs(d, exist_ok=True)

# FARFUM-RoP: put Dataset_Labels.xlsx and the extracted patient folders here
FARFUM_DIR = os.path.join(DATA_DIR, "farfum")
# Ostrava (Czech) dataset: put infant_retinal_database_info.xlsx and the extracted images here
CZECH_DIR = os.path.join(DATA_DIR, "czech")
# ResNet-50 weights (timm resnet50.a1_in1k, model.safetensors from Hugging Face)
RESNET_WEIGHTS = os.path.join(DATA_DIR, "resnet50_a1.safetensors")

# The 18 vessel features used by every model
VESSEL = ["vessel_frac", "skel_density", "branch_density", "width_p50", "width_p75", "width_p90",
          "width_p98", "width_mean", "vesselness_mean", "vesselness_skel", "n_segments",
          "tort_mean", "tort_median", "tort_p90", "tort_lenweighted", "tort_top10",
          "width_top10", "seglen_mean"]

NAMES = ["Decision tree", "Random forest", "Gradient boosted trees", "Nearest neighbors",
         "Support vector machine", "Logistic regression"]

WEIGHTS = [1.0, 2.0, 3.0, 4.0]   # positive-class weight 1 + x for x = 0, 1, 2, 3
REPEATS = 5
TARGET_SENS = 0.95


def make_model(name, w, deep):
    """Build one classifier pipeline. w is the weight of the positive class (1 + x).
    deep=True adds PCA to 50 components, used for the ResNet-50 features."""
    cw = {0: 1.0, 1: w}
    est = {
        "Decision tree": DecisionTreeClassifier(min_samples_leaf=10, class_weight=cw, random_state=0),
        "Random forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight=cw,
                                                random_state=0, n_jobs=2),
        "Gradient boosted trees": GradientBoostingClassifier(n_estimators=150, max_depth=3,
                                                             learning_rate=0.05, random_state=0),
        "Nearest neighbors": KNeighborsClassifier(n_neighbors=15),
        "Support vector machine": SVC(kernel="rbf", C=1.0, gamma="scale", probability=True,
                                      class_weight=cw, random_state=0),
        "Logistic regression": LogisticRegression(C=1.0, max_iter=5000, class_weight=cw),
    }[name]
    steps = [SimpleImputer(strategy="median"), StandardScaler()]
    if deep:
        steps.append(PCA(n_components=50, random_state=0))
    return make_pipeline(*steps, est)


def fit_predict(name, w, Xtr, ytr, Xte, deep):
    """Fit on the training rows and return the predicted probability of Plus for the test rows.
    Gradient boosting has no class_weight, so it gets the same weights as sample weights."""
    m = make_model(name, w, deep)
    if name == "Gradient boosted trees":
        m.fit(Xtr, ytr, gradientboostingclassifier__sample_weight=np.where(ytr == 1, w, 1.0))
    else:
        m.fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1]


def utility_threshold(x):
    """Utility matrix [[1, -x], [0, 1]] (rows = true class, columns = predicted class):
    predicting Plus has expected utility p, predicting not Plus has (1 - p) - x p,
    so the expected-utility decision is: predict Plus if and only if p > 1 / (2 + x)."""
    return 1.0 / (2.0 + x)
