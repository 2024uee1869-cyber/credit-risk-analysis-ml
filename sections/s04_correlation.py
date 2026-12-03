import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

"""Section 4: correlation matrix and heatmap."""
import seaborn as sns
import matplotlib.pyplot as plt
from src import common, config

DESCRIPTION = "Correlation matrix and heatmap"


def run(args=None):
    df = common.load_data(numeric=True)
    corr = df[config.NUMERICAL_COLUMNS + ["Risk_Numeric"]].corr()
    print("\n========== CORRELATION MATRIX ==========")
    print(corr.round(2))

    plt.figure(figsize=(10, 7))
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5)
    plt.title("Correlation Heatmap")
    common.save_plot("correlation_heatmap.png")
    print("\nCORRELATION ANALYSIS COMPLETED")


if __name__ == "__main__":
    common.standalone(run)
