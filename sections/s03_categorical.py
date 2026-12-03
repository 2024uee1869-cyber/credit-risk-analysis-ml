import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

"""Section 3: each categorical column vs credit risk.
Run all columns:   python run.py categorical
Run one column:    python run.py categorical --column Purpose
"""
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from src import common, config

DESCRIPTION = "Categorical columns vs risk (use --column NAME for a single plot)"


def run(args=None):
    df = common.load_data(numeric=False)
    only = getattr(args, "column", None)

    if only:
        if only not in config.CATEGORICAL_COLUMNS:
            raise SystemExit(f"'{only}' is not valid. Choose from:\n  "
                             + "\n  ".join(config.CATEGORICAL_COLUMNS))
        columns = [only]
    else:
        columns = config.CATEGORICAL_COLUMNS

    for column in columns:
        print(f"\n========== {column} vs CREDIT RISK ==========")
        pct = pd.crosstab(df[column], df["Credit_Risk"], normalize="index") * 100
        print(pct.round(2))

        plt.figure(figsize=(9, 5))
        sns.countplot(data=df, x=column, hue="Credit_Risk")
        plt.title(f"{column} vs Credit Risk")
        plt.xlabel(column); plt.ylabel("Number of Applicants")
        plt.xticks(rotation=45, ha="right")
        common.save_plot(f"{column}_vs_risk.png", show=bool(only))

    print("\nCATEGORICAL ANALYSIS COMPLETED")


if __name__ == "__main__":
    common.standalone(run)
