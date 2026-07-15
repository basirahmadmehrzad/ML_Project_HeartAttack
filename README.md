# Heart Attack Risk Prediction with Logistic Regression

Final project for **Machine Learning and Smart Systems** (BA, SS 2026, University of Europe, Potsdam).
We implement a complete, well-documented logistic regression pipeline that predicts
heart-attack risk from patient health and lifestyle data — and we evaluate it honestly.

## TL;DR
On this dataset, a correctly-built model performs **at chance level** (ROC-AUC ≈ 0.49).
The dataset is synthetically generated, so its features carry no real relationship to the
target. This is a genuine result and a lesson in *data quality mattering more than model choice*.

## Dataset
`heart_attack_prediction_dataset.csv` — the Kaggle
[Heart Attack Prediction Dataset](https://www.kaggle.com/datasets/iamsouravbanerjee/heart-attack-prediction-dataset)
(iamsouravbanerjee): 8,763 patients, 25 input columns, binary target `Heart Attack Risk`
(1 = at risk, 0 = not). Classes are imbalanced (64% / 36%).

## How to run
```bash
pip install -r requirements.txt
python heart_attack_logreg.py
```
The script prints a full step-by-step report to the console and (re)generates the five
figures in `figures/`.

## Pipeline (8 documented steps)
1. Dataset exploration — size, class balance, missing values
2. Preprocessing & feature engineering — split blood pressure, encode sex/diet, drop IDs & geography, scale
3. Stratified train/test split (80/20, seed 42)
4. Model setup — L2 logistic regression (default + class-balanced)
5. Training
6. Prediction & threshold selection
7. Evaluation — accuracy, precision, recall, F1, ROC-AUC, confusion matrix
8. Coefficient interpretation

## Results (test set = 1,753 patients)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|-------|----------|-----------|--------|----|---------|
| Majority-class baseline | 0.642 | – | – | – | 0.500 |
| Logistic regression (default) | 0.642 | 0.000 | 0.000 | 0.000 | 0.494 |
| Logistic regression (balanced) | 0.499 | 0.349 | 0.462 | 0.398 | 0.494 |

## Repository structure
```
├── heart_attack_logreg.py                # full commented pipeline
├── heart_attack_prediction_dataset.csv   # dataset
├── requirements.txt                      # dependencies
├── figures/                              # generated plots
├── Heart_Attack_Report.docx             # written report (documentation)
└── Heart_Attack_Presentation.pptx       # slide deck (presentation)
```

## Authors
Group project — roles: Coding · Presentation · Documentation.
