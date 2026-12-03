import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

"""Section 1: load the dataset and look at it."""
from src import common

DESCRIPTION = "Load dataset, shape, info, good vs bad count"


def run(args=None):
    df = common.load_data(numeric=False)
    print("\n========== FIRST 5 ROWS ==========")
    print(df.head())
    print("\n========== DATASET SHAPE ==========")
    print(df.shape)
    print("\n========== DATASET INFORMATION ==========")
    df.info()
    print("\n========== CREDIT RISK DISTRIBUTION ==========")
    print(df["Credit_Risk"].value_counts())


if __name__ == "__main__":
    common.standalone(run)
