"""Analyse one machine reading with the saved models.
Example: python src/predict.py --type L --air 301.5 --process 310.5 --rpm 1450 --torque 45 --wear 120
"""
import argparse
from pathlib import Path
import joblib
import pandas as pd

MODELS = Path(__file__).resolve().parents[1] / "models"
load = lambda name: joblib.load(MODELS / f"{name}.pkl")

parser = argparse.ArgumentParser(description="FactoryGuard AI")
parser.add_argument("--type", choices=["L", "M", "H"], required=True)
for arg in ("air", "process", "rpm", "torque", "wear"):
    parser.add_argument(f"--{arg}", type=float, required=True)
a = parser.parse_args()

row = pd.DataFrame([{
    "Air temperature [K]": a.air, "Process temperature [K]": a.process,
    "Rotational speed [rpm]": a.rpm, "Torque [Nm]": a.torque, "Tool wear [min]": a.wear,
    **{f"Type_{t}": int(a.type == t) for t in "HLM"},
}])
config = load("feature_config")
x_reg = load("regression_scaler").transform(row[config["regression"]])
x_clf = load("classification_scaler").transform(row[config["classification"]])
x_clu = load("clustering_scaler").transform(row[config["clustering"]])
label = {0: "Normal", 1: "Failure"}

print(f"Expected torque (linear):     {load('linear_regression').predict(x_reg)[0]:.2f} Nm")
print(f"Expected torque (polynomial): {load('polynomial_regression').predict(x_reg)[0]:.2f} Nm")
print("Logistic Regression:", label[load("logistic_regression").predict(x_clf)[0]])
print("Decision Tree:      ", label[load("decision_tree").predict(row[config["classification"]])[0]])
print("Operating cluster:  ", load("kmeans").predict(x_clu)[0])
