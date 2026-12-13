"""Build the FARFUM-RoP image table (work/meta.csv) from the labels file and the extracted images.

Download from figshare (doi:10.6084/m9.figshare.c.6721269.v2):
  - Dataset_Labels.xlsx
  - the 68 patientNN.rar archives, extracted into data/farfum/images/ (any folder layout)
Label coding in Dataset_Labels.xlsx: 1 = Normal, 2 = Pre-Plus, 3 = Plus (consensus column "Label").
"""
import glob, os
import pandas as pd
from config import FARFUM_DIR, WORK_DIR

raw = pd.read_excel(os.path.join(FARFUM_DIR, "Dataset_Labels.xlsx"), header=None)
hdr = raw.iloc[1].tolist(); hdr[0] = "patient"; hdr[-1] = "Label"
lab = raw.iloc[2:].copy(); lab.columns = hdr
lab["patient"] = lab["patient"].ffill()
grades = [c for c in lab.columns if str(c).startswith("Retinopathy grade")]
lab[grades + ["Label"]] = lab[grades + ["Label"]].apply(pd.to_numeric, errors="coerce")

paths = {os.path.splitext(os.path.basename(p))[0]: p
         for p in glob.glob(os.path.join(FARFUM_DIR, "images", "**", "*.jpg"), recursive=True)}
lab["img"] = lab["Image name"].astype(str).str.strip()
lab["path"] = lab["img"].map(paths)
missing = int(lab["path"].isna().sum())
if missing:
    raise SystemExit(f"{missing} labelled images were not found under {FARFUM_DIR}/images")
lab["plus"] = (lab["Label"] == 3).astype(int)
lab["preplus_or_worse"] = (lab["Label"] >= 2).astype(int)

meta = lab[["patient", "img", "path", "Label", "plus", "preplus_or_worse"] + grades].reset_index(drop=True)
meta.to_csv(os.path.join(WORK_DIR, "meta.csv"), index=False)
per = meta.groupby("patient")["plus"].max()
print(f"{len(meta)} images, {meta.patient.nunique()} infants; labels {meta.Label.value_counts().sort_index().to_dict()}; "
      f"{int(per.sum())} infants with a Plus image")
