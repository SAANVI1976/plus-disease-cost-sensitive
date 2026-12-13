# Plus Disease Detection Through Cost-Sensitive Machine Learning

Code and results for the paper *Plus Disease Detection in Retinal Images of Premature Infants Through
Cost-Sensitive Machine Learning* (Saanvi Thakur et al.).

The study compares four ways of making a classifier avoid missed cases of plus disease in retinopathy
of prematurity: no penalty, utility matrices that penalize false negatives, class-weighted training,
and a decision threshold tuned for 95% sensitivity. Six classifiers are evaluated on two feature sets
(18 automatically measured vessel features, and ResNet-50 features) with cross-validation grouped by
infant, and are then tested unchanged on an external dataset from another hospital.

## Data (not included; both are public)

| Dataset | Where | Put it in |
| --- | --- | --- |
| FARFUM-RoP (1,533 images, 68 infants) | figshare, doi:10.6084/m9.figshare.c.6721269.v2 | `data/farfum/Dataset_Labels.xlsx` and the extracted `patientNN.rar` archives in `data/farfum/images/` |
| Ostrava infant retinal image dataset (CC0) | figshare, doi:10.6084/m9.figshare.24565819 | `images_stack_without_captions.zip` extracted into `data/czech/images/` |
| ResNet-50 weights (timm `resnet50.a1_in1k`) | https://huggingface.co/timm/resnet50.a1_in1k (`model.safetensors`) | `data/resnet50_a1.safetensors` |

Other locations can be set with the environment variables `DATA_DIR`, `WORK_DIR` (intermediate files)
and `RESULTS_DIR`.

## Setup

```
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Running the analysis

Run the scripts in order from the repository folder (for example `python 01_prepare_farfum.py`).
Result files are written into the same folder:

| Script | What it does | Output |
| --- | --- | --- |
| `01_prepare_farfum.py` | Reads the consensus labels and finds every image | `work/meta.csv` |
| `02_vessel_features.py` | Measures 18 vessel features per image (`ropfeat.py`) | `work/features.csv` |
| `03_deep_features.py` | ResNet-50 features per image | `work/emb_rop.npy` |
| `04_cross_validation.py vessel` and `04_cross_validation.py deep` | 5-fold cross-validation grouped by infant, repeated 5 times, with a nested threshold for 95% sensitivity | `work/cv_results.pkl`, `work/cv_results_dl.pkl` |
| `05_utility_equivalence.py` | Checks that the utility-matrix decision equals the threshold rule p > 1/(2+x) | printed |
| `06_results_tables.py` | All metrics with bootstrap confidence intervals over infants | `rop_results_both_feature_sets.csv` |
| `07_vessel_features_by_infant.py` | Tortuosity and width of the main vessels per infant | `vessel_features_by_infant.csv` |
| `08_external_validation.py` | Tests every model on the Ostrava dataset | `external_czech_results.csv` |
| `09_vessel_check.py` | Summarizes the blinded visual check of the vessel detector | printed |
| `10_figures.py` | Draws Figures 1 to 5 | the five `.png` figures |

Cross-validation is the slowest step (roughly 10 to 30 minutes per feature set on a laptop).
All random seeds are fixed.

## Results included

- `rop_results_both_feature_sets.csv`: every model, decision rule and feature set on FARFUM-RoP
- `external_czech_results.csv`: the external test
- `czech_external_sample.csv`: the 2,414 Ostrava images used in the external test
- `vessel_check_scores_unblinded.csv`: the blinded vessel-detector scores with the image labels
- `vessel_features_by_infant.csv`: per-infant vessel measurements
- Figures 1 to 5 (the `.png` files). Figure 1 shows four FARFUM-RoP images (Akbari et al. 2024, *Scientific Data*, doi:10.1038/s41597-024-03897-7), reproduced with credit to the dataset's creators.

## Software

Python 3.13.18, NumPy 2.5.3, pandas 3.0.5, SciPy 1.18.1, scikit-learn 1.9.1, scikit-image 0.26.0,
OpenCV 5.0.0, PyTorch 2.15.0, timm 1.0.32, Matplotlib 3.11.2, Pillow 13.0.0, joblib 1.6.0,
safetensors 0.8.0, openpyxl 3.1.5.

## License

MIT (see `LICENSE`). The datasets keep their own licenses.
