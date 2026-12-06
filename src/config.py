"""Project-owned storage and shared display names."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DB = Path(os.environ.get("PAYMENT_TEST_DB", ROOT/"data/ledger.sqlite3"))
MODELS = ROOT/"models"
LOGS = Path(os.environ.get("PAYMENT_TEST_LOGS", ROOT/"logs"))
LABELS = {"fixture":"Fixture rules", "baseline":"Prior baseline", "logistic":"Logistic Regression",
          "forest":"Random Forest", "xgboost":"XGBoost"}
DEFAULTS = {"model":"fixture","threshold":0.65,"review":0.35,"high":0.80,"alerts":True,"speed":3,
            "export_rows":1000,"compact":False}

