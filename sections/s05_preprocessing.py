import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

"""Section 5: encoding and train/test split."""
from src import common

DESCRIPTION = "One-hot encoding and 80/20 train-test split"


def run(args=None):
    df, X, y, X_train, X_test, y_train, y_test = common.prepare_data()
    print("\n========== ENCODED DATA ==========")
    print(X.head())
    print("\n========== FEATURES SHAPE ==========")
    print(X.shape)
    print("\n========== TARGET DISTRIBUTION ==========")
    print(y.value_counts())
    print("\n========== TRAIN TEST SPLIT ==========")
    print("X_train:", X_train.shape)
    print("X_test:", X_test.shape)
    print("y_train:", y_train.shape)
    print("y_test:", y_test.shape)
    print("\nDATA PREPROCESSING COMPLETED")


if __name__ == "__main__":
    common.standalone(run)
