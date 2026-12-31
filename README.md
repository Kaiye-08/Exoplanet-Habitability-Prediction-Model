# Exoplanet Habitability Prediction

Classifies exoplanets into three classes: not habitable (0) and two rare habitable groups (1 and 2).

## Data

Habitable Worlds Catalog (`hwc.csv`): 5,599 planets and 95 numeric features. Only 70 planets (1.25%) are labelled habitable.

## Method

- Removed `P_ESI`, `P_HABZONE_OPT` and `P_HABZONE_CON`, which are closely tied to the label
- Stratified 80/20 train/test split
- Imputing, scaling and resampling fitted inside a pipeline on training data only
- Compared 4 classifiers (SVM, Logistic Regression, MLP, KNN) with 4 resampling methods (SMOTE, ADASYN, SMOTETomek, ClusterCentroids)
- Chose the model by 5-fold cross-validated macro F1

## Results

Selected model: **SVM + SMOTETomek** (tied with SVM + SMOTE in cross-validation).

| Model | CV macro F1 | Test macro F1 | Habitable detected | False positives |
|---|---|---|---|---|
| SVM + SMOTETomek (selected) | 0.720 | 0.587 | 11 of 14 | 6 |
| Logistic Regression + ADASYN | 0.653 | 0.581 | 14 of 14 | 16 |

"Detected" means a habitable planet was predicted as either habitable class.

## Limitations

- The test set has only 14 habitable planets, so scores can change a lot with a few errors.
- The model struggles to separate the two habitable classes.
- Remaining features may still carry information used to define the label.

## Run

Put `hwc.csv` in `Dataset/` (or upload it when asked) and run `Exoplanet_Habitability_Index.ipynb`.

Requirements: `pandas`, `numpy`, `scikit-learn`, `imbalanced-learn`, `matplotlib`, `joblib`.
