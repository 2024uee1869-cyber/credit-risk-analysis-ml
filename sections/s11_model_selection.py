import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

"""Section 11: pick best model, save comparison table and model files."""
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from src import common, config

DESCRIPTION = "Select best model by AUC, save comparison CSV and model info"


def run(args=None):
    _, _, _, _, X_test, _, y_test = common.prepare_data()
    lr, rf = common.get_logistic(), common.get_rf()
    best_model, best_name, best_auc, auc_lr, auc_rf = common.select_best()

    print("\n========== FINAL MODEL SELECTION ==========")
    print("Selected Model:", best_name)
    print("Selected Model AUC:", round(best_auc, 4))

    y_lr, y_rf = lr.predict(X_test), rf.predict(X_test)
    comparison = pd.DataFrame({
        "Model": ["Logistic Regression", "Random Forest"],
        "Accuracy": [accuracy_score(y_test, y_lr), accuracy_score(y_test, y_rf)],
        "Precision_Bad": [precision_score(y_test, y_lr, zero_division=0), precision_score(y_test, y_rf, zero_division=0)],
        "Recall_Bad": [recall_score(y_test, y_lr, zero_division=0), recall_score(y_test, y_rf, zero_division=0)],
        "F1_Score_Bad": [f1_score(y_test, y_lr, zero_division=0), f1_score(y_test, y_rf, zero_division=0)],
        "AUC": [auc_lr, auc_rf],
    })
    comparison.to_csv(config.REPORTS_DIR / "model_comparison.csv", index=False)
    print("\n========== FINAL MODEL COMPARISON ==========")
    print(comparison.round(4))

    _, X, _, _, _, _, _ = common.prepare_data()
    joblib.dump(best_model, config.MODELS_DIR / "best_credit_risk_model.pkl")
    joblib.dump(list(X.columns), config.MODELS_DIR / "feature_columns.pkl")
    joblib.dump({"selected_model": best_name, "selected_auc": float(best_auc),
                 "target_mapping": {"Good": 0, "Bad": 1}, "prediction_threshold": 0.5},
                config.MODELS_DIR / "model_info.pkl")
    print(f"\nSaved comparison to {config.REPORTS_DIR / 'model_comparison.csv'}")
    print(f"Saved models to {config.MODELS_DIR}")


if __name__ == "__main__":
    common.standalone(run)
