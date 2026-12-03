import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

"""Section 7: train Random Forest and save it."""
from src import common

DESCRIPTION = "Train Random Forest (saves model)"


def run(args=None):
    model = common.train_rf()
    _, _, _, _, X_test, _, _ = common.prepare_data()
    print("Random Forest trained and saved.")
    print("First 10 predictions:", model.predict(X_test)[:10])


if __name__ == "__main__":
    common.standalone(run)
