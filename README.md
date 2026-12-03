# Credit Risk Analysis (German Credit Data)

Run from the project folder with the venv active.

    python run.py list                      show all sections
    python run.py eda                       one section
    python run.py eda --no-show             save plots only
    python run.py categorical --column Purpose
    python run.py roc
    python run.py predict --row 25
    python run.py all                       everything in order

Each section also runs on its own: `python sections/s02_eda.py`

Outputs: outputs/plots, outputs/models, outputs/reports
Trained models are saved and reused. Use `--retrain` to train again.
