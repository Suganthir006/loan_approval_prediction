"""
Loan Approval Prediction - End-to-End Training Pipeline
Dataset: loan_data_new.csv
"""

import os
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    RocCurveDisplay
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier

warnings.filterwarnings('ignore')

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "loan_data_new.csv"
MODELS_DIR = BASE_DIR / "models"
STATIC_DIR = BASE_DIR / "static"
MODELS_DIR.mkdir(exist_ok=True)
STATIC_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.2


def load_and_clean(path: Path) -> pd.DataFrame:
    """Load dataset and perform basic cleaning."""
    df = pd.read_csv(path)
    print(f"[INFO] Loaded shape: {df.shape}")

    # Fix column name typo for consistency
    df = df.rename(columns={"Home Onwership": "Home_Ownership"})

    # Standardize column names (spaces → underscores)
    df.columns = [c.strip().replace(" ", "_") for c in df.columns]

    # Remove extreme outliers (Age > 100 or Employee_Experience > 60 are unrealistic)
    before = len(df)
    df = df[(df["Age"] <= 100) & (df["Employee_Experience"] <= 60)]
    print(f"[INFO] Removed {before - len(df)} extreme outliers (Age/Experience)")

    # Cap very high incomes at 99.5th percentile to reduce skew impact
    income_cap = df["Person_Income"].quantile(0.995)
    df["Person_Income"] = df["Person_Income"].clip(upper=income_cap)

    print(f"[INFO] Cleaned shape: {df.shape}")
    return df


def perform_eda(df: pd.DataFrame) -> None:
    """Generate EDA plots and save to static/."""
    print("[INFO] Running EDA & Visualization...")

    # 1. Target distribution
    plt.figure(figsize=(6, 4))
    ax = sns.countplot(x="Loan_Status", data=df, palette="viridis")
    plt.title("Loan Status Distribution (0 = Rejected, 1 = Approved)")
    for p in ax.patches:
        ax.annotate(f"{int(p.get_height())}", (p.get_x() + p.get_width()/2, p.get_height()),
                    ha="center", va="bottom")
    plt.tight_layout()
    plt.savefig(STATIC_DIR / "target_distribution.png", dpi=120)
    plt.close()

    # 2. Correlation heatmap (numerical only)
    num_cols = ["Age", "Person_Income", "Employee_Experience", "Loan_Amount",
                "Loan_interest_Rate", "Loan_percentage", "Credit_History", "Credit_Score"]
    plt.figure(figsize=(10, 8))
    corr = df[num_cols + ["Loan_Status"]].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(STATIC_DIR / "correlation_heatmap.png", dpi=120)
    plt.close()

    # 3. Loan Intent vs Status
    plt.figure(figsize=(10, 5))
    sns.countplot(x="Loan_Intent", hue="Loan_Status", data=df, palette="Set2")
    plt.title("Loan Intent by Approval Status")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(STATIC_DIR / "loan_intent_vs_status.png", dpi=120)
    plt.close()

    # 4. Home Ownership vs Status
    plt.figure(figsize=(8, 5))
    sns.countplot(x="Home_Ownership", hue="Loan_Status", data=df, palette="Set1")
    plt.title("Home Ownership by Approval Status")
    plt.tight_layout()
    plt.savefig(STATIC_DIR / "home_ownership_vs_status.png", dpi=120)
    plt.close()

    # 5. Credit Score distribution by Status
    plt.figure(figsize=(8, 5))
    sns.boxplot(x="Loan_Status", y="Credit_Score", data=df, palette="pastel")
    plt.title("Credit Score by Loan Status")
    plt.tight_layout()
    plt.savefig(STATIC_DIR / "credit_score_boxplot.png", dpi=120)
    plt.close()

    # 6. Income vs Loan Amount scatter
    plt.figure(figsize=(8, 5))
    sample = df.sample(min(5000, len(df)), random_state=RANDOM_STATE)
    sns.scatterplot(x="Person_Income", y="Loan_Amount", hue="Loan_Status",
                    data=sample, alpha=0.5, palette="coolwarm")
    plt.title("Person Income vs Loan Amount (sampled)")
    plt.tight_layout()
    plt.savefig(STATIC_DIR / "income_vs_loan_amount.png", dpi=120)
    plt.close()

    print(f"[INFO] EDA plots saved to {STATIC_DIR}")


def prepare_features(df: pd.DataFrame):
    """Encode categoricals, split, scale."""
    target = "Loan_Status"
    cat_cols = ["Gender", "Education", "Home_Ownership", "Loan_Intent", "Previous_Loan"]
    num_cols = ["Age", "Person_Income", "Employee_Experience", "Loan_Amount",
                "Loan_interest_Rate", "Loan_percentage", "Credit_History", "Credit_Score"]

    X = df[cat_cols + num_cols].copy()
    y = df[target].copy()

    # Label encode categoricals (store encoders)
    encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        encoders[col] = le

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    X_train_scaled[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_test_scaled[num_cols] = scaler.transform(X_test[num_cols])

    # Also keep unscaled versions for tree models
    return (X_train, X_test, X_train_scaled, X_test_scaled,
            y_train, y_test, encoders, scaler, cat_cols, num_cols)


def train_baseline_models(X_train, X_test, X_train_s, X_test_s, y_train, y_test):
    """Train multiple classification models and return results."""
    models = {
        "Logistic Regression": (LogisticRegression(max_iter=1000, random_state=RANDOM_STATE), True),
        "Decision Tree": (DecisionTreeClassifier(random_state=RANDOM_STATE), False),
        "Random Forest": (RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1), False),
        "Gradient Boosting": (GradientBoostingClassifier(random_state=RANDOM_STATE), False),
        "K-Nearest Neighbors": (KNeighborsClassifier(n_neighbors=5), True),
        "XGBoost": (XGBClassifier(use_label_encoder=False, eval_metric="logloss",
                                  random_state=RANDOM_STATE, n_jobs=-1), False),
    }

    results = []
    trained = {}

    for name, (model, use_scaled) in models.items():
        print(f"[INFO] Training {name}...")
        Xt, Xte = (X_train_s, X_test_s) if use_scaled else (X_train, X_test)
        model.fit(Xt, y_train)
        y_pred = model.predict(Xte)
        y_prob = model.predict_proba(Xte)[:, 1] if hasattr(model, "predict_proba") else y_pred

        metrics = {
            "Model": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, zero_division=0),
            "Recall": recall_score(y_test, y_pred, zero_division=0),
            "F1-Score": f1_score(y_test, y_pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, y_prob),
        }
        results.append(metrics)
        trained[name] = (model, use_scaled)
        print(f"       Accuracy={metrics['Accuracy']:.4f}  F1={metrics['F1-Score']:.4f}  AUC={metrics['ROC-AUC']:.4f}")

    results_df = pd.DataFrame(results).sort_values("F1-Score", ascending=False)
    results_df.to_csv(MODELS_DIR / "baseline_results.csv", index=False)
    print("\n[INFO] Baseline results:")
    print(results_df.to_string(index=False))
    return results_df, trained


def improve_best_model(X_train, y_train, X_test, y_test):
    """Hyperparameter tuning on the best model (XGBoost / Random Forest)."""
    print("\n[INFO] Starting hyperparameter tuning (XGBoost)...")

    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [3, 5, 7],
        "learning_rate": [0.05, 0.1],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.8, 1.0],
    }

    xgb = XGBClassifier(use_label_encoder=False, eval_metric="logloss",
                        random_state=RANDOM_STATE, n_jobs=-1)

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    grid = GridSearchCV(xgb, param_grid, scoring="f1", cv=cv, n_jobs=-1, verbose=1)
    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_
    print(f"[INFO] Best params: {grid.best_params_}")
    print(f"[INFO] Best CV F1: {grid.best_score_:.4f}")

    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1]

    final_metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1-Score": f1_score(y_test, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, y_prob),
    }
    print("[INFO] Tuned model test metrics:", final_metrics)

    # Confusion matrix plot
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Rejected", "Approved"],
                yticklabels=["Rejected", "Approved"])
    plt.title("Confusion Matrix - Tuned XGBoost")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(STATIC_DIR / "confusion_matrix.png", dpi=120)
    plt.close()

    # ROC curve
    plt.figure(figsize=(6, 5))
    RocCurveDisplay.from_predictions(y_test, y_prob)
    plt.title("ROC Curve - Tuned XGBoost")
    plt.tight_layout()
    plt.savefig(STATIC_DIR / "roc_curve.png", dpi=120)
    plt.close()

    # Feature importance
    importance = pd.Series(best_model.feature_importances_, index=X_train.columns)
    importance = importance.sort_values(ascending=False)
    plt.figure(figsize=(8, 5))
    importance.plot(kind="barh", color="teal")
    plt.title("Feature Importance - Tuned XGBoost")
    plt.tight_layout()
    plt.savefig(STATIC_DIR / "feature_importance.png", dpi=120)
    plt.close()

    # Save classification report
    report = classification_report(y_test, y_pred, target_names=["Rejected", "Approved"])
    with open(MODELS_DIR / "classification_report.txt", "w") as f:
        f.write(report)
        f.write("\n\nBest Params:\n")
        f.write(str(grid.best_params_))
        f.write("\n\nFinal Metrics:\n")
        f.write(str(final_metrics))

    return best_model, final_metrics, grid.best_params_


def main():
    print("=" * 60)
    print("LOAN APPROVAL PREDICTION - TRAINING PIPELINE")
    print("=" * 60)

    df = load_and_clean(DATA_PATH)
    perform_eda(df)

    (X_train, X_test, X_train_s, X_test_s,
     y_train, y_test, encoders, scaler, cat_cols, num_cols) = prepare_features(df)

    results_df, trained = train_baseline_models(
        X_train, X_test, X_train_s, X_test_s, y_train, y_test
    )

    # Improve best model (XGBoost uses unscaled data)
    best_model, final_metrics, best_params = improve_best_model(
        X_train, y_train, X_test, y_test
    )

    # Save artifacts
    artifacts = {
        "model": best_model,
        "encoders": encoders,
        "scaler": scaler,
        "cat_cols": cat_cols,
        "num_cols": num_cols,
        "feature_names": list(X_train.columns),
        "best_params": best_params,
        "metrics": final_metrics,
    }
    joblib.dump(artifacts, MODELS_DIR / "loan_approval_artifacts.pkl")
    print(f"\n[INFO] Artifacts saved to {MODELS_DIR / 'loan_approval_artifacts.pkl'}")

    # Also save a simple model-only file for convenience
    joblib.dump(best_model, MODELS_DIR / "best_model.pkl")
    print("[INFO] Pipeline completed successfully!")


if __name__ == "__main__":
    main()
