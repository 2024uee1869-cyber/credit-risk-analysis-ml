import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

"""Section 9: ROC curve and AUC."""
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score
from src import common

DESCRIPTION = "ROC curve and AUC comparison"


def run(args=None):
    _, _, _, _, X_test, _, y_test = common.prepare_data()
    lr, rf = common.get_logistic(), common.get_rf()
    p_lr = lr.predict_proba(X_test)[:, 1]
    p_rf = rf.predict_proba(X_test)[:, 1]
    auc_lr, auc_rf = roc_auc_score(y_test, p_lr), roc_auc_score(y_test, p_rf)
    print("\n========== ROC CURVE AND AUC ==========")
    print("Logistic Regression AUC:", auc_lr)
    print("Random Forest AUC:", auc_rf)

    fpr_l, tpr_l, _ = roc_curve(y_test, p_lr)
    fpr_r, tpr_r, _ = roc_curve(y_test, p_rf)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr_l, tpr_l, label=f"Logistic Regression (AUC = {auc_lr:.3f})")
    plt.plot(fpr_r, tpr_r, label=f"Random Forest (AUC = {auc_rf:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", label="Random Classifier")
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("ROC Curve Comparison"); plt.legend()
    common.save_plot("roc_curve_comparison.png")
    print("\nROC ANALYSIS COMPLETED")


if __name__ == "__main__":
    common.standalone(run)
