"""Paths, column names and global switches for the project."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "statlog+german+credit+data" / "german.data"

OUT_DIR = BASE_DIR / "outputs"
PLOTS_DIR = OUT_DIR / "plots"
MODELS_DIR = OUT_DIR / "models"
REPORTS_DIR = OUT_DIR / "reports"
for _d in (PLOTS_DIR, MODELS_DIR, REPORTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Switches (run.py changes these from the command line)
SHOW = True       # False = only save plots, do not open windows
RETRAIN = False   # True = ignore saved models and train again

COLUMNS = [
    "Checking_Account", "Duration", "Credit_History", "Purpose", "Credit_Amount",
    "Savings_Account", "Employment", "Installment_Rate", "Personal_Status_Sex",
    "Other_Debtors", "Residence_Since", "Property", "Age", "Other_Installment_Plans",
    "Housing", "Existing_Credits", "Job", "Dependents", "Telephone", "Foreign_Worker",
    "Credit_Risk",
]

CATEGORICAL_COLUMNS = [
    "Checking_Account", "Credit_History", "Purpose", "Savings_Account", "Employment",
    "Personal_Status_Sex", "Other_Debtors", "Property", "Other_Installment_Plans",
    "Housing", "Job", "Telephone", "Foreign_Worker",
]

NUMERICAL_COLUMNS = [
    "Duration", "Credit_Amount", "Installment_Rate", "Residence_Since",
    "Age", "Existing_Credits", "Dependents",
]
