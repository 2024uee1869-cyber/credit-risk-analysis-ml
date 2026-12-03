import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

"""Section 12: predict risk for one applicant.
Default uses dataset row 0 as a demo. Use another row:  python run.py predict --row 25
"""
import pandas as pd
from src import common, config

DESCRIPTION = "Predict credit risk for one applicant (--row N picks a dataset row)"


def predict_applicant(applicant_data, df, X, best_model):
    applicant_df = pd.DataFrame([applicant_data])
    expected = list(df.drop(columns=["Credit_Risk", "Risk_Numeric"]).columns)
    missing = set(expected) - set(applicant_df.columns)
    if missing:
        raise ValueError(f"Missing applicant features: {missing}")
    applicant_df = applicant_df[expected]
    encoded = pd.get_dummies(applicant_df, dtype=int).reindex(columns=X.columns, fill_value=0)
    prediction = best_model.predict(encoded)[0]
    bad_prob = best_model.predict_proba(encoded)[0][1]
    return ("Bad Credit Risk" if prediction == 1 else "Good Credit Risk"), bad_prob


def run(args=None):
    row = getattr(args, "row", 0) or 0
    df, X, _, _, _, _, _ = common.prepare_data()
    if not 0 <= row < len(df):
        raise SystemExit(f"--row must be between 0 and {len(df) - 1}")
    best_model, best_name, _, _, _ = common.select_best()

    # Demo only: an existing dataset row. Replace with a real new applicant's details.
    demo = df.drop(columns=["Credit_Risk", "Risk_Numeric"]).iloc[row].to_dict()
    result, prob = predict_applicant(demo, df, X, best_model)

    print("\n========== NEW APPLICANT PREDICTION ==========")
    print("Dataset row used:", row, "| actual label:", df.loc[row, "Credit_Risk"])
    print("Model used:", best_name)
    print("Applicant Prediction:", result)
    print("Probability of Bad Credit Risk:", round(prob * 100, 2), "%")

    pd.DataFrame([{"Row": row, "Prediction": result, "Bad_Risk_Probability": prob,
                   "Model_Used": best_name}]).to_csv(config.REPORTS_DIR / "demo_prediction.csv", index=False)
    print(f"Saved to {config.REPORTS_DIR / 'demo_prediction.csv'}")


if __name__ == "__main__":
    common.standalone(run)
