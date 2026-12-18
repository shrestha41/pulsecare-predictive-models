"""
PulseCare Health Systems - Baseline Predictive Models (Lesson 8 Individual Assignment)
AIM 401 - Python Programming for Data Science

Pipeline
    Part 1  Load the 60,000-record dataset, create Target_Alert, build X and y,
            split 80/20 (random_state=42).
    Task 2  Standardise the features (scaler fitted on the training data only).
    Task 3  Logistic Regression: predict an ABNORMAL Heart Rate Alert;
            accuracy_score and confusion_matrix.
    Task 4  Linear Regression: predict Systolic Blood Pressure;
            r2_score and mean_squared_error.

Usage:  python pulsecare_baseline_models.py
        (keep Synthetic_patient-HealthCare-Monitoring_dataset.csv in the same folder)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # draw to files; the notebook shows charts inline
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, mean_squared_error,
                             r2_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Configuration: column names exactly as they appear in the dataset
# ---------------------------------------------------------------------------
CSV_PATH = "Synthetic_patient-HealthCare-Monitoring_dataset.csv"
FIG_DIR = Path("figures")
RANDOM_STATE = 42
TEST_SIZE = 0.20

COL_HR_ALERT = "Heart Rate Alert"
COL_SPO2 = "SpO2 Level (%)"
COL_TEMP = "Body Temperature (°C)"
COL_SYS = "Systolic Blood Pressure (mmHg)"
COL_DIA = "Diastolic Blood Pressure (mmHg)"
COL_HR = "Heart Rate (bpm)"
TARGET = "Target_Alert"

CLASS_FEATURES = [COL_SPO2, COL_TEMP, COL_SYS, COL_DIA]   # Task 3 features
REG_FEATURES = [COL_HR, COL_DIA, COL_TEMP]                # Task 4 features
REG_TARGET = COL_SYS


# ---------------------------------------------------------------------------
# Part 1: loading, target encoding, feature/target isolation, splitting
# ---------------------------------------------------------------------------
def load_data(path=CSV_PATH):
    """Read the CSV file and stop early if a required column is missing."""
    df = pd.read_csv(path)
    needed = set(CLASS_FEATURES + REG_FEATURES + [COL_HR_ALERT, REG_TARGET])
    absent = sorted(needed - set(df.columns))
    if absent:
        raise KeyError(f"Missing columns {absent}. Columns found: {list(df.columns)}")
    return df


def add_target(df):
    """Target_Alert = 1 when Heart Rate Alert is ABNORMAL, 0 when it is NORMAL."""
    df[TARGET] = (df[COL_HR_ALERT] == "ABNORMAL").astype(int)
    return df


def split_classification(df):
    """X (4 vitals) and y (Target_Alert), split 80/20 with random_state=42."""
    X, y = df[CLASS_FEATURES], df[TARGET]
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)


# ---------------------------------------------------------------------------
# Task 2: scaling (fit on the training data only to avoid data leakage)
# ---------------------------------------------------------------------------
def scale_features(X_train, X_test):
    """Fit StandardScaler on X_train, then transform both X_train and X_test."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return scaler, X_train_scaled, X_test_scaled


# ---------------------------------------------------------------------------
# Task 3: classification
# ---------------------------------------------------------------------------
def train_classifier(X_train_scaled, y_train):
    """Fit a LogisticRegression model on the scaled training data."""
    model = LogisticRegression()
    model.fit(X_train_scaled, y_train)
    return model


def evaluate_classifier(y_test, y_pred_class):
    """Accuracy, confusion matrix and the recall of the ABNORMAL class."""
    return {"accuracy": accuracy_score(y_test, y_pred_class),
            "confusion": confusion_matrix(y_test, y_pred_class),
            "recall_abnormal": recall_score(y_test, y_pred_class)}


def baseline_accuracy(X_train_scaled, y_train, X_test_scaled, y_test):
    """Accuracy of always predicting the most common class (sanity check)."""
    dummy = DummyClassifier(strategy="most_frequent").fit(X_train_scaled, y_train)
    return accuracy_score(y_test, dummy.predict(X_test_scaled))


def coefficient_table(model, features):
    """Logistic-regression coefficients (per 1 standard deviation) and odds ratios."""
    coefs = pd.Series(model.coef_[0], index=features)
    return pd.DataFrame({"Coefficient": coefs.round(3),
                         "Odds ratio": np.exp(coefs).round(3)})


# ---------------------------------------------------------------------------
# Task 4: regression
# ---------------------------------------------------------------------------
def split_regression(df):
    """X_reg (3 vitals) and y_reg (systolic pressure), split 80/20."""
    X_reg, y_reg = df[REG_FEATURES], df[REG_TARGET]
    return train_test_split(X_reg, y_reg, test_size=TEST_SIZE, random_state=RANDOM_STATE)


def train_regressor(X_train, y_train):
    """Fit an ordinary least-squares LinearRegression model."""
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model


def evaluate_regressor(y_test, y_pred_reg):
    """R-squared, Mean Squared Error and its square root (RMSE, in mmHg)."""
    mse = mean_squared_error(y_test, y_pred_reg)
    return {"r2": r2_score(y_test, y_pred_reg), "mse": mse, "rmse": float(np.sqrt(mse))}


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def save(fig, name):
    """Save a figure to the figures folder (created on first use)."""
    FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(FIG_DIR / name, dpi=200, bbox_inches="tight")


def plot_confusion(cm):
    """Confusion matrix heat map with counts."""
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(cm, annot=True, fmt=",d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["NORMAL (0)", "ABNORMAL (1)"],
                yticklabels=["NORMAL (0)", "ABNORMAL (1)"])
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    ax.set_title("Confusion Matrix: Heart Rate Alert", fontsize=12, weight="bold")
    save(fig, "fig_confusion_matrix.png")
    return fig


def plot_actual_vs_predicted(y_test, y_pred_reg):
    """Actual vs predicted systolic pressure with the perfect-fit line."""
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.scatter(y_test, y_pred_reg, s=8, alpha=0.25, color="#0072B2")
    lims = [min(y_test.min(), y_pred_reg.min()), max(y_test.max(), y_pred_reg.max())]
    ax.plot(lims, lims, color="#D55E00", linestyle="--", label="Perfect prediction")
    ax.set_xlabel("Actual " + COL_SYS)
    ax.set_ylabel("Predicted " + COL_SYS)
    ax.set_title("Linear Regression: Actual vs Predicted Systolic Pressure",
                 fontsize=12, weight="bold")
    ax.legend(loc="upper left")
    save(fig, "fig_actual_vs_predicted.png")
    return fig


# ---------------------------------------------------------------------------
# Validation: independent re-calculation of the headline numbers
# ---------------------------------------------------------------------------
def validate(df, y_test, y_pred_class, cm, Xr_train, yr_train, yr_test, y_pred_reg, out):
    """Cross-check the scikit-learn results with plain NumPy / pandas."""
    hr_rule = ((df[COL_HR] < 60) | (df[COL_HR] > 100)).astype(int)
    A = np.column_stack([np.ones(len(Xr_train)), Xr_train.to_numpy()])
    beta = np.linalg.lstsq(A, yr_train.to_numpy(), rcond=None)[0]   # normal-equation fit
    return {
        "accuracy_from_matrix": (cm[0, 0] + cm[1, 1]) / cm.sum(),
        "accuracy_by_hand": float((y_test.to_numpy() == y_pred_class).mean()),
        "matrix_total": int(cm.sum()),
        "alert_equals_hr_rule": bool((hr_rule == df[TARGET]).all()),
        "mse_by_hand": float(((yr_test.to_numpy() - y_pred_reg) ** 2).mean()),
        "r2_by_hand": float(1 - ((yr_test - y_pred_reg) ** 2).sum()
                            / ((yr_test - yr_test.mean()) ** 2).sum()),
        "lstsq_coefficients": np.round(beta[1:], 3).tolist(),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    sns.set_theme(style="whitegrid", context="notebook")
    df = add_target(load_data())
    print(f"Loaded {df.shape[0]:,} rows x {df.shape[1]} columns")

    # ---- Part 1 and Task 2 --------------------------------------------------
    X_train, X_test, y_train, y_test = split_classification(df)
    print(f"Train: {len(X_train):,} rows | Test: {len(X_test):,} rows")
    scaler, X_train_scaled, X_test_scaled = scale_features(X_train, X_test)

    # ---- Task 3 -------------------------------------------------------------
    clf = train_classifier(X_train_scaled, y_train)
    y_pred_class = clf.predict(X_test_scaled)
    res = evaluate_classifier(y_test, y_pred_class)
    print(f"\nAccuracy: {res['accuracy']:.4f}")
    print("Confusion matrix:\n", res["confusion"])
    print(f"Recall (ABNORMAL): {res['recall_abnormal']:.4f}")
    print(f"Majority-class baseline accuracy: "
          f"{baseline_accuracy(X_train_scaled, y_train, X_test_scaled, y_test):.4f}")
    print(coefficient_table(clf, CLASS_FEATURES).to_string())
    plot_confusion(res["confusion"])

    # ---- Task 4 -------------------------------------------------------------
    Xr_train, Xr_test, yr_train, yr_test = split_regression(df)
    reg = train_regressor(Xr_train, yr_train)
    y_pred_reg = reg.predict(Xr_test)
    out = evaluate_regressor(yr_test, y_pred_reg)
    print(f"\nR2 score: {out['r2']:.4f}")
    print(f"Mean Squared Error: {out['mse']:.2f}  (RMSE = {out['rmse']:.2f} mmHg)")
    print(pd.Series(reg.coef_, index=REG_FEATURES).round(3).to_string())
    plot_actual_vs_predicted(yr_test, y_pred_reg)

    print("\nValidation:")
    for k, v in validate(df, y_test, y_pred_class, res["confusion"], Xr_train,
                         yr_train, yr_test, y_pred_reg, out).items():
        print(f"  {k}: {v}")
    print(f"\nCharts saved in: {FIG_DIR.resolve()}")


if __name__ == "__main__":
    main()
