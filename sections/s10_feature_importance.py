import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

"""Section 10: which features matter most."""
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from src import common

DESCRIPTION = "Top features: Random Forest importance + Logistic coefficients"


def run(args=None):
    _, X, _, X_train, _, _, _ = common.prepare_data()
    lr, rf = common.get_logistic(), common.get_rf()

    rf_imp = pd.DataFrame({"Feature": X_train.columns, "Importance": rf.feature_importances_})
    rf_imp = rf_imp.sort_values(by="Importance", ascending=False)
    print("\nTop 10 Random Forest Features:")
    print(rf_imp.head(10))

    plt.figure(figsize=(10, 6))
    sns.barplot(data=rf_imp.head(10), x="Importance", y="Feature")
    plt.title("Top 10 Important Features - Random Forest")
    common.save_plot("feature_importance.png")

    coefs = pd.DataFrame({"Feature": X_train.columns,
                          "Coefficient": lr.named_steps["model"].coef_[0]})
    coefs["Absolute_Importance"] = coefs["Coefficient"].abs()
    coefs = coefs.sort_values(by="Absolute_Importance", ascending=False)
    print("\nTop 10 Logistic Regression Features:")
    print(coefs.head(10))
    print("\nFEATURE IMPORTANCE ANALYSIS COMPLETED")


if __name__ == "__main__":
    common.standalone(run)
