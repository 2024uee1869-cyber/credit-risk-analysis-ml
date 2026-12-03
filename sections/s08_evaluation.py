import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

"""Section 8: accuracy, precision, recall, F1 and confusion matrices."""
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)
from src import common

DESCRIPTION = "Metrics + confusion matrices for both models"


def report(name, y_test, y_pred):
    print(f"\n----- {name.upper()} -----")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Precision:", precision_score(y_test, y_pred, zero_division=0))
    print("Recall:", recall_score(y_test, y_pred, zero_division=0))
    print("F1 Score:", f1_score(y_test, y_pred, zero_division=0))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Good", "Bad"], zero_division=0))


def plot_cm(cm, title, cmap, filename):
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap=cmap,
                xticklabels=["Good", "Bad"], yticklabels=["Good", "Bad"])
    plt.title(title); plt.xlabel("Predicted"); plt.ylabel("Actual")
    common.save_plot(filename)


def run(args=None):
    _, _, _, _, X_test, _, y_test = common.prepare_data()
    lr, rf = common.get_logistic(), common.get_rf()
    y_lr, y_rf = lr.predict(X_test), rf.predict(X_test)

    print("\n========== MODEL EVALUATION ==========")
    report("Logistic Regression", y_test, y_lr)
    report("Random Forest", y_test, y_rf)

    cm_lr, cm_rf = confusion_matrix(y_test, y_lr), confusion_matrix(y_test, y_rf)
    print("\nLogistic Regression Confusion Matrix:\n", cm_lr)
    print("\nRandom Forest Confusion Matrix:\n", cm_rf)

    plot_cm(cm_lr, "Logistic Regression Confusion Matrix", "Blues", "logistic_confusion_matrix.png")
    plot_cm(cm_rf, "Random Forest Confusion Matrix", "Greens", "random_forest_confusion_matrix.png")
    print("\nMODEL EVALUATION COMPLETED")


if __name__ == "__main__":
    common.standalone(run)
