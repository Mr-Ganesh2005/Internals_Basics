"""
Task 3 — Model Promotion
Trains a challenger model (random_state=99), registers as version 2,
compares MAE against version 1, assigns "production" alias to the winner.
Saves results/step3_s7.json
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
from mlflow import MlflowClient

BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH   = os.path.join(BASE_DIR, "data", "training_data.csv")
MODELS_DIR  = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
REGISTERED_MODEL_NAME = "audittrail-audit-completion-days-predictor"
ALIAS = "production"


def load_meta() -> dict:
    path = os.path.join(RESULTS_DIR, "_meta.json")
    if not os.path.exists(path):
        raise FileNotFoundError("Run train.py and register_model.py first.")
    with open(path) as f:
        return json.load(f)


def load_step1() -> dict:
    path = os.path.join(RESULTS_DIR, "step1_s1.json")
    with open(path) as f:
        return json.load(f)


def build_model(model_name: str, random_state: int):
    if model_name == "LinearRegression":
        return LinearRegression(fit_intercept=True), {"fit_intercept": True}
    else:
        params = {"n_estimators": 100, "random_state": random_state, "max_depth": None}
        return RandomForestRegressor(**params), params


def compute_mae(y_true, y_pred) -> float:
    return round(float(mean_absolute_error(y_true, y_pred)), 4)


def train_challenger(model_name: str, experiment_id: str,
                     X_train, X_test, y_train, y_test) -> tuple[float, str]:
    """Train challenger with random_state=99, log to MLflow."""
    model, params = build_model(model_name, random_state=99)

    with mlflow.start_run(experiment_id=experiment_id,
                          run_name=f"{model_name}_challenger_rs99") as run:
        mlflow.set_tag("domain", "compliance___grc")
        mlflow.set_tag("variant", "challenger")
        mlflow.log_params(params)

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        mae  = compute_mae(y_test.values, y_pred)
        rmse = round(float(np.sqrt(mean_squared_error(y_test, y_pred))), 4)
        r2   = round(float(r2_score(y_test, y_pred)), 4)
        mask = y_test != 0
        mape = round(float(np.mean(np.abs((y_test[mask].values - y_pred[mask.values]) /
                                          y_test[mask].values)) * 100), 4)
        mlflow.log_metrics({"mae": mae, "rmse": rmse, "r2": r2, "mape": mape})
        mlflow.sklearn.log_model(model, artifact_path="model")
        run_id = run.info.run_id

    # Save locally
    path = os.path.join(MODELS_DIR, f"{model_name.lower()}_challenger_rs99.pkl")
    with open(path, "wb") as f:
        pickle.dump(model, f)

    print(f"[Challenger] MAE={mae}  run_id={run_id}")
    return mae, run_id


def main():
    mlflow.set_tracking_uri(f"file://{os.path.join(BASE_DIR, 'mlruns')}")
    client = MlflowClient()

    meta   = load_meta()
    step1  = load_step1()

    model_name    = meta["best_model"]
    experiment_id = meta["experiment_id"]
    v1_version    = meta["v1_version"]
    v1_mae        = step1["best_metric_value"]

    # ── Data ───────────────────────────────────────────────────────────────
    df = pd.read_csv(DATA_PATH)
    X  = df.drop(columns=["audit_completion_days"])
    y  = df["audit_completion_days"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # ── Train challenger ──────────────────────────────────────────────────
    v2_mae, v2_run_id = train_challenger(
        model_name, experiment_id, X_train, X_test, y_train, y_test
    )

    # ── Register challenger as version 2 ──────────────────────────────────
    model_uri = f"runs:/{v2_run_id}/model"
    mv2 = mlflow.register_model(model_uri=model_uri, name=REGISTERED_MODEL_NAME)
    v2_version = int(mv2.version)
    print(f"Challenger registered as version {v2_version}")

    # ── Assign "production" alias to the better version ──────────────────
    if v2_mae < v1_mae:
        winner_version = v2_version
        action = "promoted"
        print(f"Challenger (v{v2_version}) wins — MAE {v2_mae} < {v1_mae}")
    else:
        winner_version = v1_version
        action = "kept"
        print(f"Champion (v{v1_version}) retained — MAE {v1_mae} <= {v2_mae}")

    client.set_registered_model_alias(
        name=REGISTERED_MODEL_NAME,
        alias=ALIAS,
        version=str(winner_version),
    )
    print(f'Alias "{ALIAS}" → version {winner_version}')

    # Persist for Task 4
    meta["production_version"] = winner_version
    meta["production_mae"]     = v1_mae if winner_version == v1_version else v2_mae
    meta["v2_version"]         = v2_version
    meta["v2_run_id"]          = v2_run_id
    meta["v2_mae"]             = v2_mae
    with open(os.path.join(RESULTS_DIR, "_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    result = {
        "registered_model_name": REGISTERED_MODEL_NAME,
        "alias_name":            ALIAS,
        "champion_version":      v1_version,
        "challenger_version":    v2_version,
        "action":                action,
    }
    out_path = os.path.join(RESULTS_DIR, "step3_s7.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)

    print(f"\n✅ Task 3 done. Production alias → version {winner_version} ({action})")
    print(f"   Results saved → {out_path}")
    return result


if __name__ == "__main__":
    main()
