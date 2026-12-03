"""Shared helpers: data loading, preprocessing, models, plot saving, CLI flags."""
import argparse
import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import config


# ---------- data ----------
def load_data(numeric=True):
    if not config.DATA_PATH.exists():
        raise SystemExit(f"Dataset not found at: {config.DATA_PATH}\n"
                         "Keep the folder 'statlog+german+credit+data' inside the project folder.")
    df = pd.read_csv(config.DATA_PATH, sep=r"\s+", header=None, names=config.COLUMNS)
    df["Credit_Risk"] = df["Credit_Risk"].map({1: "Good", 2: "Bad"})
    if numeric:
        df["Risk_Numeric"] = df["Credit_Risk"].map({"Good": 0, "Bad": 1})
    return df


def prepare_data():
    """Returns df, X (encoded), y, and the train/test split."""
    df = load_data(numeric=True)
    X = df.drop(columns=["Credit_Risk", "Risk_Numeric"])
    y = df["Risk_Numeric"]
    X = pd.get_dummies(X, drop_first=True, dtype=int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y)
    return df, X, y, X_train, X_test, y_train, y_test


# ---------- models ----------
LOGISTIC_FILE = config.MODELS_DIR / "logistic_regression_model.pkl"
RF_FILE = config.MODELS_DIR / "random_forest_model.pkl"


def train_logistic():
    _, _, _, X_train, _, y_train, _ = prepare_data()
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
    ])
    model.fit(X_train, y_train)
    joblib.dump(model, LOGISTIC_FILE)
    return model


def train_rf():
    _, _, _, X_train, _, y_train, _ = prepare_data()
    model = RandomForestClassifier(
        n_estimators=200, max_depth=8, min_samples_split=5, min_samples_leaf=2,
        class_weight="balanced", random_state=42)
    model.fit(X_train, y_train)
    joblib.dump(model, RF_FILE)
    return model


def get_logistic():
    if LOGISTIC_FILE.exists() and not config.RETRAIN:
        return joblib.load(LOGISTIC_FILE)
    print("[info] Training Logistic Regression (no saved model found)...")
    return train_logistic()


def get_rf():
    if RF_FILE.exists() and not config.RETRAIN:
        return joblib.load(RF_FILE)
    print("[info] Training Random Forest (no saved model found)...")
    return train_rf()


def select_best():
    """Pick the model with the higher AUC. Returns model, name, auc, auc_lr, auc_rf."""
    _, _, _, _, X_test, _, y_test = prepare_data()
    lr, rf = get_logistic(), get_rf()
    auc_lr = roc_auc_score(y_test, lr.predict_proba(X_test)[:, 1])
    auc_rf = roc_auc_score(y_test, rf.predict_proba(X_test)[:, 1])
    if auc_lr >= auc_rf:
        return lr, "Logistic Regression", auc_lr, auc_lr, auc_rf
    return rf, "Random Forest", auc_rf, auc_lr, auc_rf


# ---------- plots ----------
def save_plot(filename, show=True):
    plt.tight_layout()
    path = config.PLOTS_DIR / filename
    plt.savefig(path, dpi=150)
    print(f"[saved] {path}")
    if show and config.SHOW:
        plt.show()
    else:
        plt.close()


# ---------- command line ----------
def add_common_flags(parser):
    parser.add_argument("--no-show", action="store_true",
                        help="save plots only, do not open plot windows")
    parser.add_argument("--retrain", action="store_true",
                        help="ignore saved models and train again")
    parser.add_argument("--column", default=None,
                        help="(categorical section) analyse only this column")
    parser.add_argument("--row", type=int, default=0,
                        help="(predict section) dataset row to use as demo applicant")


def apply_flags(args):
    if args.no_show:
        config.SHOW = False
    if args.retrain:
        config.RETRAIN = True


def standalone(run_fn):
    """Lets a section file be run directly: python sections/s02_eda.py --no-show"""
    parser = argparse.ArgumentParser()
    add_common_flags(parser)
    args = parser.parse_args()
    apply_flags(args)
    run_fn(args)
