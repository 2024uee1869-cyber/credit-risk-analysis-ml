"""Run any section of the project from the terminal.

Examples:
    python run.py list
    python run.py eda
    python run.py eda --no-show
    python run.py categorical --column Purpose
    python run.py roc
    python run.py predict --row 25
    python run.py all
"""
import argparse
import importlib

from src import common, config

SECTIONS = {
    "load":        ("sections.s01_load_data",          "Load dataset, shape, info, good vs bad count"),
    "eda":         ("sections.s02_eda",                "EDA: missing values, summary, 4 plots"),
    "categorical": ("sections.s03_categorical",        "Categorical columns vs risk (--column NAME for one plot)"),
    "correlation": ("sections.s04_correlation",        "Correlation matrix and heatmap"),
    "preprocess":  ("sections.s05_preprocessing",      "One-hot encoding and train-test split"),
    "logistic":    ("sections.s06_logistic",           "Train Logistic Regression (saves model)"),
    "forest":      ("sections.s07_random_forest",      "Train Random Forest (saves model)"),
    "evaluate":    ("sections.s08_evaluation",         "Metrics and confusion matrices"),
    "roc":         ("sections.s09_roc_auc",            "ROC curve and AUC"),
    "importance":  ("sections.s10_feature_importance", "Top features"),
    "select":      ("sections.s11_model_selection",    "Best model, comparison CSV, saved model files"),
    "predict":     ("sections.s12_predict",            "Predict one applicant (--row N)"),
}


def show_list():
    print("\nAvailable sections:\n")
    for key, (_, desc) in SECTIONS.items():
        print(f"  {key:<12} {desc}")
    print("\n  all          Run every section in order (plots are saved, not shown)")
    print("\nFlags: --no-show  --retrain  --column NAME  --row N\n")


def main():
    parser = argparse.ArgumentParser(description="Credit risk project runner")
    parser.add_argument("section", help="section name, 'list' or 'all'")
    common.add_common_flags(parser)
    args = parser.parse_args()

    if args.section == "list":
        return show_list()

    common.apply_flags(args)

    if args.section == "all":
        config.SHOW = False
        for key, (module, _) in SECTIONS.items():
            print(f"\n################ {key.upper()} ################")
            importlib.import_module(module).run(args)
        print("\nAll sections done. Check the outputs folder.")
        return

    if args.section not in SECTIONS:
        print(f"Unknown section '{args.section}'.")
        return show_list()

    importlib.import_module(SECTIONS[args.section][0]).run(args)


if __name__ == "__main__":
    main()
