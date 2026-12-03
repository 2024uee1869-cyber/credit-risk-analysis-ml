# Credit Risk Analysis using Machine Learning

An end-to-end Machine Learning project that analyzes the **German Credit Dataset** to evaluate credit risk and predict whether an applicant represents a Good or Bad credit risk.

The project uses Python and Scikit-learn to perform data analysis, visualization, preprocessing, model training, evaluation, and prediction through a modular, section-based structure.

## Project Features

- Exploratory Data Analysis (EDA)
- Categorical feature analysis
- Correlation analysis and data preprocessing
- Credit risk classification using:
  - Logistic Regression
  - Random Forest
- Model evaluation and comparison
- ROC curve and AUC score analysis
- Feature importance visualization
- Model saving and reuse
- Prediction on individual dataset records

## Dataset

**German Credit Data (Statlog)**

- Total records: 1,000
- Input features: 20
- Target classes:
  - Good Credit Risk
  - Bad Credit Risk

The dataset is used to study applicant characteristics and identify potential credit risks.

## Project Structure

```text
Credit Risk Analysis (ML)/
│
├── outputs/
│   ├── plots/
│   ├── models/
│   └── reports/
│
├── sections/
│   ├── s01_...
│   ├── s02_...
│   └── ...
│
├── src/
│   ├── config.py
│   └── common.py
│
├── statlog+german+credit+data/
│   └── german.data
│
├── run.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/credit-risk-analysis-ml.git
cd credit-risk-analysis-ml
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

## Running the Project

Run commands from the project root directory with the virtual environment activated.

| Command | Description |
|---|---|
| `python run.py list` | List all available sections |
| `python run.py eda` | Run Exploratory Data Analysis |
| `python run.py eda --no-show` | Save plots without displaying them |
| `python run.py categorical --column Purpose` | Analyze a specific categorical feature |
| `python run.py roc` | Generate ROC curve and evaluate AUC |
| `python run.py predict --row 25` | Predict credit risk for a dataset row |
| `python run.py all` | Execute all sections in sequence |

Individual sections can also be executed directly:

```bash
python sections/s02_eda.py
```

Use `--retrain` when you want to train the models again instead of reusing saved models.

## Outputs

Generated files are organized into three directories:

- **outputs/plots/** – Data visualizations, correlation plots, ROC curves, and feature importance charts.
- **outputs/models/** – Trained machine learning models.
- **outputs/reports/** – Evaluation reports and other generated results.

## Machine Learning Workflow

1. Load and understand the German Credit Dataset.
2. Perform exploratory data analysis.
3. Analyze categorical and numerical features.
4. Preprocess data for machine learning.
5. Train Logistic Regression and Random Forest models.
6. Evaluate and compare model performance.
7. Select the best-performing model based on ROC-AUC.
8. Save the trained model and generate predictions.

## Objective

The objective is to demonstrate an end-to-end credit risk classification workflow and understand how machine learning can support data-driven credit risk assessment.

---

**Note:** This project is developed for educational and analytical purposes. Its predictions should not be used as the sole basis for real-world lending decisions.
