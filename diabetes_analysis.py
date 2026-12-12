"""
Diabetes Data Exploration and Prediction
Educational project using the Pima Indians Diabetes dataset.

Run from the project root:
    python src/diabetes_analysis.py

Place the downloaded dataset at:
    dataset/diabetes.csv
"""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, RocCurveDisplay
)

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "dataset" / "diabetes.csv"
OUTPUT = ROOT / "outputs"
OUTPUT.mkdir(exist_ok=True)

COLUMNS = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age", "Outcome"
]
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

def load_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\\n"
            "Download the CSV using the link in dataset/DOWNLOAD_DATASET.txt "
            "and save it as dataset/diabetes.csv."
        )
    # The common original Pima CSV is headerless. If it already has headers,
    # use them; otherwise assign the documented nine column names.
    df = pd.read_csv(path)
    if df.shape[1] == 9 and not set(COLUMNS).issubset(df.columns):
        df = pd.read_csv(path, header=None, names=COLUMNS)
    if not set(COLUMNS).issubset(df.columns):
        raise ValueError(f"Expected columns: {COLUMNS}; found: {list(df.columns)}")
    return df[COLUMNS].copy()

def main():
    df = load_data(DATA_PATH)
    print("\\n--- DATA OVERVIEW ---")
    print("Shape:", df.shape)
    print(df.head())
    print("\\nData types:\\n", df.dtypes)
    print("\\nMissing values before cleaning:\\n", df.isna().sum())
    print("\\nDuplicate rows:", df.duplicated().sum())
    print("\\nOutcome counts:\\n", df["Outcome"].value_counts().sort_index())

    # In this dataset, zero is an invalid/missing placeholder for several
    # clinical measurements. Zero pregnancies is valid and is NOT replaced.
    df = df.drop_duplicates().copy()
    for col in ZERO_AS_MISSING:
        df.loc[df[col] == 0, col] = np.nan

    print("\\n--- SUMMARY AFTER ZERO PLACEHOLDER HANDLING ---")
    print(df.describe().round(2))
    print("\\nMissing values after handling zero placeholders:\\n", df.isna().sum())

    # EDA charts
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(6, 4))
    sns.countplot(data=df, x="Outcome")
    plt.title("Diabetes Outcome Distribution (0 = No, 1 = Yes)")
    plt.tight_layout()
    plt.savefig(OUTPUT / "outcome_distribution.png", dpi=150)
    plt.close()

    plt.figure(figsize=(9, 6))
    sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="Blues", fmt=".2f")
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(OUTPUT / "correlation_heatmap.png", dpi=150)
    plt.close()

    plt.figure(figsize=(7, 4))
    sns.histplot(data=df, x="Glucose", hue="Outcome", kde=True, element="step")
    plt.title("Glucose Distribution by Outcome")
    plt.tight_layout()
    plt.savefig(OUTPUT / "glucose_by_outcome.png", dpi=150)
    plt.close()

    df.to_csv(OUTPUT / "diabetes_cleaned.csv", index=False)

    X = df.drop(columns="Outcome")
    y = df["Outcome"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    models = {
        "Logistic Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, class_weight="balanced"))
        ]),
        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(
                n_estimators=300, random_state=42, class_weight="balanced"
            ))
        ])
    }

    results = []
    best_name, best_model, best_f1 = None, None, -1
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        probability = model.predict_proba(X_test)[:, 1]
        row = {
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred, zero_division=0),
            "F1": f1_score(y_test, pred, zero_division=0),
            "ROC_AUC": roc_auc_score(y_test, probability)
        }
        results.append(row)
        print(f"\\n--- {name} ---")
        print(pd.Series(row).to_string())
        print(classification_report(y_test, pred, zero_division=0))
        if row["F1"] > best_f1:
            best_name, best_model, best_f1 = name, model, row["F1"]

    results_df = pd.DataFrame(results).sort_values("F1", ascending=False)
    results_df.to_csv(OUTPUT / "model_comparison.csv", index=False)
    print("\\nModel comparison:\\n", results_df.round(3).to_string(index=False))
    print("\\nSelected model by test F1:", best_name)

    best_pred = best_model.predict(X_test)
    cm = confusion_matrix(y_test, best_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Predicted No", "Predicted Yes"],
                yticklabels=["Actual No", "Actual Yes"])
    plt.title(f"Confusion Matrix - {best_name}")
    plt.tight_layout()
    plt.savefig(OUTPUT / "confusion_matrix.png", dpi=150)
    plt.close()

    RocCurveDisplay.from_estimator(best_model, X_test, y_test)
    plt.title(f"ROC Curve - {best_name}")
    plt.tight_layout()
    plt.savefig(OUTPUT / "roc_curve.png", dpi=150)
    plt.close()

    test_results = X_test.copy()
    test_results["Actual_Outcome"] = y_test
    test_results["Predicted_Outcome"] = best_pred
    test_results["Predicted_Probability"] = best_model.predict_proba(X_test)[:, 1]
    test_results.to_csv(OUTPUT / "test_set_predictions.csv", index=False)

    print(f"\\nOutputs saved in: {OUTPUT}")
    print("This is an educational model only, not a diagnostic or clinical decision tool.")

if __name__ == "__main__":
    main()
