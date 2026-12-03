import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

"""Section 2: exploratory data analysis (4 plots)."""
import seaborn as sns
import matplotlib.pyplot as plt
from src import common

DESCRIPTION = "EDA: missing values, summary, risk/age/amount/duration plots"


def run(args=None):
    df = common.load_data(numeric=False)

    print("\n========== MISSING VALUES ==========")
    print(df.isnull().sum())
    print("\n========== STATISTICAL SUMMARY ==========")
    print(df.describe())
    print("\n========== CREDIT RISK PERCENTAGE ==========")
    print(df["Credit_Risk"].value_counts(normalize=True) * 100)

    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(7, 5))
    sns.countplot(data=df, x="Credit_Risk")
    plt.title("Good vs Bad Credit Applicants")
    plt.xlabel("Credit Risk"); plt.ylabel("Number of Applicants")
    common.save_plot("credit_risk_distribution.png")

    plt.figure(figsize=(8, 5))
    sns.histplot(data=df, x="Age", bins=20, kde=True)
    plt.title("Age Distribution of Applicants")
    plt.xlabel("Age"); plt.ylabel("Frequency")
    common.save_plot("age_distribution.png")

    plt.figure(figsize=(8, 5))
    sns.histplot(data=df, x="Credit_Amount", bins=30, kde=True)
    plt.title("Credit Amount Distribution")
    plt.xlabel("Credit Amount"); plt.ylabel("Frequency")
    common.save_plot("credit_amount_distribution.png")

    plt.figure(figsize=(8, 5))
    sns.boxplot(data=df, x="Credit_Risk", y="Duration")
    plt.title("Loan Duration vs Credit Risk")
    plt.xlabel("Credit Risk"); plt.ylabel("Duration (Months)")
    common.save_plot("duration_vs_risk.png")

    print("\nEDA COMPLETED")


if __name__ == "__main__":
    common.standalone(run)
