"""
Task 1 — Experiment Tracking & Model Comparison
Trains LinearRegression and RandomForestRegressor, logs to MLflow,
selects best model by MAE, saves results/step1_s1.json
"""

import os
import json
import pickle
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import mlflow
import mlflow.sklearn

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH  = os.path.join(BASE_DIR, "data", "training_data.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
EXPERIMENT_NAME = "audittrail-audit-completion-days"
DOMAIN_TAG = "compliance___grc"

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


def load_data(path: str):
    df = pd.read_csv(path)
    X = df.drop(columns=["audit_completion_days"])
    y = df["audit_completion_days"]
    return X, y


def compute_metrics(y_true, y_pred) -> dict:
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)
    # MAPE — guard against zero targets
    mask = y_true != 0
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    return {"mae": round(mae, 4), "rmse": round(rmse, 4),
            "r2": round(r2, 4), "mape": round(mape, 4)}


def train_and_log(model, model_name: str, params: dict,
                  X_train, X_test, y_train, y_test,
                  experiment_id: str) -> tuple[dict, str, object]:
    """Train a model, log to MLflow, return (metrics, run_id, fitted_model)."""
    with mlflow.start_run(experiment_id=experiment_id, run_name=model_name) as run:
        mlflow.set_tag("domain", DOMAIN_TAG)
        mlflow.log_params(params)

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        metrics = compute_metrics(y_test.values, y_pred)

        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, artifact_path="model")

        run_id = run.info.run_id

    # Save model locally
    model_path = os.path.join(MODELS_DIR, f"{model_name.lower().replace(' ', '_')}.pkl")
    with open(model_path, "wb") as f:
        pickle.dump(model, f)

    print(f"[{model_name}] MAE={metrics['mae']}  RMSE={metrics['rmse']}"
          f"  R²={metrics['r2']}  MAPE={metrics['mape']}%  run_id={run_id}")
    return metrics, run_id, model


def main():
    # ── MLflow setup ───────────────────────────────────────────────────────
    mlflow.set_tracking_uri(f"file://{os.path.join(BASE_DIR, 'mlruns')}")
    mlflow.set_experiment(EXPERIMENT_NAME)
    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    experiment_id = experiment.experiment_id

    # ── Data ───────────────────────────────────────────────────────────────
    X, y = load_data(DATA_PATH)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # ── Model 1: LinearRegression ──────────────────────────────────────────
    lr_params = {"fit_intercept": True}
    lr_model  = LinearRegression(**lr_params)
    lr_metrics, lr_run_id, lr_fitted = train_and_log(
        lr_model, "LinearRegression", lr_params,
        X_train, X_test, y_train, y_test, experiment_id
    )

    # ── Model 2: RandomForestRegressor ────────────────────────────────────
    rf_params = {"n_estimators": 100, "random_state": 42, "max_depth": None}
    rf_model  = RandomForestRegressor(**rf_params)
    rf_metrics, rf_run_id, rf_fitted = train_and_log(
        rf_model, "RandomForest", rf_params,
        X_train, X_test, y_train, y_test, experiment_id
    )

    # ── Best model by MAE ─────────────────────────────────────────────────
    models_summary = [
        {"name": "LinearRegression", **lr_metrics},
        {"name": "RandomForest",     **rf_metrics},
    ]
    best = min(models_summary, key=lambda m: m["mae"])

    # Save the best run_id so downstream scripts can read it
    meta = {
        "best_model":       best["name"],
        "best_run_id":      lr_run_id if best["name"] == "LinearRegression" else rf_run_id,
        "experiment_id":    experiment_id,
        "experiment_name":  EXPERIMENT_NAME,
    }
    with open(os.path.join(RESULTS_DIR, "_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    # ── Step 1 output ─────────────────────────────────────────────────────
    result = {
        "experiment_name":  EXPERIMENT_NAME,
        "models":           models_summary,
        "best_model":       best["name"],
        "best_metric_name": "mae",
        "best_metric_value": best["mae"],
    }
    out_path = os.path.join(RESULTS_DIR, "step1_s1.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)

    print(f"\n✅ Task 1 done. Best model: {best['name']} (MAE={best['mae']})")
    print(f"   Results saved → {out_path}")
    return result


if __name__ == "__main__":
    main()
