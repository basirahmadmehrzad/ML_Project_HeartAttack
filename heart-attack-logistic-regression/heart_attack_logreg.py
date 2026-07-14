"""
============================================================================
Heart Attack Risk Prediction with Logistic Regression
Machine Learning and Smart Systems — BA, SS 2026, University of Europe
============================================================================

Complete, well-documented logistic regression pipeline for the Kaggle
"Heart Attack Prediction Dataset" (iamsouravbanerjee), 8,763 patients.

Pipeline stages (each maps to a documented step in the report):
    1. Dataset exploration        (distributions, correlations, missing values)
    2. Data preprocessing          (feature engineering, encoding, scaling)
    3. Train-test split            (stratified, fixed random state)
    4. Model setup                 (solver, regularisation, class weighting)
    5. Model training              (fitting, convergence)
    6. Prediction generation       (probabilities, threshold selection)
    7. Performance evaluation       (accuracy, precision, recall, F1, AUC)
    8. Results interpretation       (coefficients / feature importance)

Target: "Heart Attack Risk"  (1 = at risk, 0 = not at risk).

Run:  python heart_attack_logreg.py
Outputs: a full console report and figures saved to ./figures/
============================================================================
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report,
                             roc_auc_score, roc_curve)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

RED, GREEN, BLUE = "#D1495B", "#4C9F70", "#30638E"


def section(title):
    print("\n" + "=" * 74)
    print(title)
    print("=" * 74)


# ==========================================================================
# STEP 1 — DATASET EXPLORATION
# What: Load the data, inspect size, missing values, class balance and how
#       strongly each feature is (linearly) related to the target.
# Why:  We must understand the data before modelling — especially the class
#       imbalance and whether any feature carries usable signal.
# ==========================================================================
def step1_explore(csv_path):
    section("STEP 1 - Dataset exploration")
    df = pd.read_csv(csv_path)
    print(f"Rows, columns : {df.shape}")
    print(f"Missing values: {int(df.isna().sum().sum())}")
    print(f"Duplicate rows: {int(df.duplicated().sum())}")

    n = len(df)
    c = df["Heart Attack Risk"].value_counts().sort_index()
    print("\nClass balance (Heart Attack Risk):")
    print(f"  0 (no risk): {c.get(0,0)}  ({c.get(0,0)/n:5.1%})")
    print(f"  1 (at risk): {c.get(1,0)}  ({c.get(1,0)/n:5.1%})")
    print(f"  -> Majority-class baseline accuracy = {max(c)/n:.3f}")

    # Figure: class balance
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    ax.bar(["No risk (0)", "At risk (1)"], c.values, color=[GREEN, RED])
    for i, v in enumerate(c.values):
        ax.text(i, v + 40, str(v), ha="center", fontweight="bold")
    ax.set_ylabel("Number of patients")
    ax.set_title("Target class balance (imbalanced)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "01_class_balance.png"), dpi=150)
    plt.close(fig)
    return df


# ==========================================================================
# STEP 2 — DATA PREPROCESSING & FEATURE ENGINEERING
# What: Turn the raw, mixed-type columns into a clean numeric feature matrix:
#         - drop the non-predictive identifier (Patient ID)
#         - split "Blood Pressure" (e.g. "158/88") into systolic & diastolic
#         - encode Sex as 0/1 and one-hot encode Diet
#         - drop non-clinical geography (Country / Continent / Hemisphere)
#         - standardise the continuous numeric features
# Why:  Logistic regression needs numeric, comparably-scaled inputs. The
#       geography and ID columns are identifiers, not clinical risk factors,
#       so removing them is principled feature selection.
# ==========================================================================
def step2_preprocess(df):
    section("STEP 2 - Data preprocessing & feature engineering")
    df = df.copy()

    df = df.drop(columns=["Patient ID"])
    bp = df["Blood Pressure"].str.split("/", expand=True).astype(int)
    df["Systolic_BP"], df["Diastolic_BP"] = bp[0], bp[1]
    df = df.drop(columns=["Blood Pressure"])
    print("Split 'Blood Pressure' -> Systolic_BP + Diastolic_BP")

    df["Sex"] = (df["Sex"] == "Male").astype(int)
    print("Encoded Sex (Male=1, Female=0)")

    df = df.drop(columns=["Country", "Continent", "Hemisphere"])
    print("Dropped non-clinical geography: Country, Continent, Hemisphere")

    df = pd.get_dummies(df, columns=["Diet"], drop_first=True)
    print("One-hot encoded Diet (Healthy, Unhealthy; Average = baseline)")

    y = df["Heart Attack Risk"].astype(int)
    X = df.drop(columns=["Heart Attack Risk"]).astype(float)

    continuous = ["Age", "Cholesterol", "Heart Rate", "Exercise Hours Per Week",
                  "Sedentary Hours Per Day", "Income", "BMI", "Triglycerides",
                  "Stress Level", "Physical Activity Days Per Week",
                  "Sleep Hours Per Day", "Systolic_BP", "Diastolic_BP"]
    continuous = [c for c in continuous if c in X.columns]
    print(f"\nFinal feature count: {X.shape[1]}")
    print(f"Continuous features scaled with StandardScaler (fit on TRAIN only).")

    # Figure: correlation of each feature with the target
    corr = pd.concat([X, y], axis=1).corr(numeric_only=True)["Heart Attack Risk"] \
             .drop("Heart Attack Risk").sort_values(key=abs, ascending=False)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    colors = [RED if v > 0 else GREEN for v in corr.values]
    ax.barh(corr.index[::-1], corr.values[::-1], color=colors[::-1])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Pearson correlation with Heart Attack Risk")
    ax.set_title("Feature-target correlation (all near zero)", fontweight="bold")
    ax.set_xlim(-0.06, 0.06)
    fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "02_target_correlation.png"), dpi=150)
    plt.close(fig)
    print("\nStrongest |correlation| with target:")
    for k, v in corr.head(5).items():
        print(f"  {k:32s} {v:+.4f}")
    print("  (all |r| < 0.05 -> essentially no linear signal)")

    return X, y, continuous


# ==========================================================================
# STEP 3 — TRAIN-TEST SPLIT (stratified)
# ==========================================================================
def step3_split(X, y):
    section("STEP 3 - Stratified train/test split")
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)
    print(f"Train: {len(Xtr)} rows | at-risk rate {ytr.mean():.1%}")
    print(f"Test : {len(Xte)} rows | at-risk rate {yte.mean():.1%}")
    return Xtr, Xte, ytr, yte


# ==========================================================================
# STEPS 4 & 5 — MODEL SETUP & TRAINING
# What: Standardise, then train TWO logistic regression models:
#         (A) default, and (B) class_weight="balanced" to counter the 64/36
#             class imbalance so the model actually predicts the minority class.
# Why:  P(y=1|x) = 1/(1+e^-z). L2 regularisation controls overfitting; the
#       balanced variant re-weights the loss so recall on at-risk patients is
#       not simply thrown away in favour of majority-class accuracy.
# ==========================================================================
def step45_train(Xtr, Xte, ytr, continuous):
    section("STEPS 4 & 5 - Model setup and training")
    scaler = StandardScaler()
    Xtr_s, Xte_s = Xtr.copy(), Xte.copy()
    Xtr_s[continuous] = scaler.fit_transform(Xtr[continuous])
    Xte_s[continuous] = scaler.transform(Xte[continuous])

    model = LogisticRegression(penalty="l2", C=1.0, solver="lbfgs",
                               max_iter=2000, random_state=RANDOM_STATE)
    model.fit(Xtr_s, ytr)

    model_bal = LogisticRegression(penalty="l2", C=1.0, solver="lbfgs",
                                   max_iter=2000, random_state=RANDOM_STATE,
                                   class_weight="balanced")
    model_bal.fit(Xtr_s, ytr)
    print(f"Model A (default) : converged in {model.n_iter_[0]} iterations")
    print(f"Model B (balanced): converged in {model_bal.n_iter_[0]} iterations")
    return model, model_bal, scaler, Xtr_s, Xte_s


# ==========================================================================
# STEP 6 — PREDICTION GENERATION & THRESHOLD SELECTION
# ==========================================================================
def step6_predict(model, model_bal, Xte_s, yte):
    section("STEP 6 - Prediction generation & threshold selection")
    proba = model.predict_proba(Xte_s)[:, 1]
    print("Default model - metrics across thresholds:")
    print(f"{'Threshold':>10} {'Accuracy':>9} {'Precision':>10} {'Recall':>8} {'F1':>7}")
    for t in [0.30, 0.36, 0.40, 0.50]:
        pred = (proba >= t).astype(int)
        print(f"{t:>10.2f} {accuracy_score(yte,pred):>9.3f} "
              f"{precision_score(yte,pred,zero_division=0):>10.3f} "
              f"{recall_score(yte,pred):>8.3f} {f1_score(yte,pred):>7.3f}")
    proba_bal = model_bal.predict_proba(Xte_s)[:, 1]
    return proba, proba_bal


# ==========================================================================
# STEP 7 — PERFORMANCE EVALUATION (both models)
# ==========================================================================
def evaluate(name, yte, pred, proba):
    acc = accuracy_score(yte, pred); prec = precision_score(yte, pred, zero_division=0)
    rec = recall_score(yte, pred); f1 = f1_score(yte, pred, zero_division=0)
    auc = roc_auc_score(yte, proba)
    print(f"\n[{name}] acc={acc:.3f} prec={prec:.3f} rec={rec:.3f} "
          f"f1={f1:.3f} auc={auc:.3f}")
    return dict(name=name, acc=acc, prec=prec, rec=rec, f1=f1, auc=auc,
                cm=confusion_matrix(yte, pred))


def step7_evaluate(model, model_bal, Xte_s, yte, proba, proba_bal):
    section("STEP 7 - Performance evaluation")
    mA = evaluate("Default (t=0.50)", yte, (proba >= 0.50).astype(int), proba)
    mB = evaluate("Balanced (t=0.50)", yte, (proba_bal >= 0.50).astype(int), proba_bal)
    print(f"\nMajority-class baseline accuracy = {max(np.bincount(yte))/len(yte):.3f}")
    print("\nClassification report - balanced model:")
    print(classification_report(yte, (proba_bal >= 0.50).astype(int),
                                target_names=["No risk", "At risk"], zero_division=0))

    # Figure: confusion matrices side by side
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    for ax, m in zip(axes, [mA, mB]):
        cm = m["cm"]; im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["No risk", "At risk"]); ax.set_yticklabels(["No risk", "At risk"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        ax.set_title(m["name"], fontweight="bold")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=14,
                        color="white" if cm[i, j] > cm.max()/2 else "black", fontweight="bold")
    fig.suptitle("Confusion matrices", fontweight="bold")
    fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "03_confusion_matrices.png"), dpi=150)
    plt.close(fig)

    # Figure: ROC curve (both)
    fig, ax = plt.subplots(figsize=(5.0, 4.4))
    for proba_x, lbl, col in [(proba, "Default", BLUE), (proba_bal, "Balanced", RED)]:
        fpr, tpr, _ = roc_curve(yte, proba_x)
        ax.plot(fpr, tpr, lw=2, color=col, label=f"{lbl} (AUC={roc_auc_score(yte,proba_x):.3f})")
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1, label="Random (AUC=0.500)")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("ROC curve - both models track the diagonal", fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "04_roc_curve.png"), dpi=150)
    plt.close(fig)
    return mA, mB


# ==========================================================================
# STEP 8 — RESULTS INTERPRETATION (coefficients / feature importance)
# ==========================================================================
def step8_interpret(model, feature_names):
    section("STEP 8 - Coefficient interpretation (feature importance)")
    coefs = pd.Series(model.coef_[0], index=feature_names)
    top = coefs.sort_values(key=abs, ascending=False)
    print("Largest-magnitude coefficients (log-odds) - default model:")
    for name, c in top.head(8).items():
        print(f"  {name:32s} {c:+.4f}  (odds x {np.exp(c):.3f})")
    print(f"\nMax |coefficient| = {top.abs().max():.4f}  -> all effects are tiny,")
    print("consistent with the near-zero feature-target correlations.")

    order = coefs.sort_values()
    colors = [RED if v > 0 else GREEN for v in order.values]
    fig, ax = plt.subplots(figsize=(8, 6.5))
    ax.barh(order.index, order.values, color=colors)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Coefficient (log-odds)")
    ax.set_title("Logistic regression coefficients (all near zero)", fontweight="bold")
    fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "05_coefficients.png"), dpi=150)
    plt.close(fig)
    return coefs


if __name__ == "__main__":
    CSV = os.path.join(HERE, "heart_attack_prediction_dataset.csv")
    df = step1_explore(CSV)
    X, y, continuous = step2_preprocess(df)
    Xtr, Xte, ytr, yte = step3_split(X, y)
    model, model_bal, scaler, Xtr_s, Xte_s = step45_train(Xtr, Xte, ytr, continuous)
    proba, proba_bal = step6_predict(model, model_bal, Xte_s, yte)
    mA, mB = step7_evaluate(model, model_bal, Xte_s, yte, proba, proba_bal)
    coefs = step8_interpret(model, X.columns)

    section("SUMMARY")
    base = max(np.bincount(yte)) / len(yte)
    print(f"Majority-class baseline : {base:.1%} accuracy")
    print(f"Default  model : acc {mA['acc']:.1%} | recall {mA['rec']:.1%} | AUC {mA['auc']:.3f}")
    print(f"Balanced model : acc {mB['acc']:.1%} | recall {mB['rec']:.1%} | AUC {mB['auc']:.3f}")
    print("Conclusion: ROC-AUC ~ 0.50 -> the model cannot separate the classes.")
    print("The dataset is synthetic and carries no usable linear signal.")
    print(f"Figures written to: {FIG_DIR}")
