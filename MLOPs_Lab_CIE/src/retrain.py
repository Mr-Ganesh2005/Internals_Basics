"""
Task 4 — Retraining Pipeline
Combines training_data.csv + new_data.csv, retrains best model type,
compares with production champion, promotes only if MAE improves by >= 0.3.
Saves results/step4_s8.json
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

BASE_DIR       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_PATH     = os.path.join(BASE_DIR, "data", "training_data.csv")
NEW_DATA_PATH  = os.path.join(BASE_DIR, "data", "new_data.csv")
MODELS_DIR     = os.path.join(BASE_DIR, "models")
RESULTS_DIR    = os.path.join(BASE_DIR, "results")
REGISTERED_MODEL_NAME = "audittrail-audit-completion-days-predictor"
ALIAS                 = "production"
MIN_IMPROVEMENT       = 0.3


def load_meta() -> dict:
    path = os.path.join(RESULTS_DIR, "_meta.json")
    if not os.path.exists(path):
        raise FileNotFoundError(
            "Run train.py, register_model.py, and promote_model.py first."
        )
    with open(path) as f:
        return json.load(f)


def build_model(model_name: str):
    if model_name == "LinearRegression":
        return LinearRegression(fit_intercept=True), {"fit_intercept": True}
    params = {"n_estimators": 100, "random_state": 42, "max_depth": None}
    return RandomForestRegressor(**params), params


def compute_mae(y_true, y_pred) -> float:
    return round(float(mean_absolute_error(y_true, y_pred)), 4)


def retrain_on_combined(model_name: str, experiment_id: str,
                        X_train_comb, y_train_comb,
                        X_test, y_test) -> tuple[float, str]:
    """Retrain model on combined dataset, log to MLflow."""
    model, params = build_model(model_name)

    with mlflow.start_run(experiment_id=experiment_id,
                          run_name=f"{model_name}_retrained_combined") as run:
        mlflow.set_tag("domain", "compliance___grc")
        mlflow.set_tag("variant", "retrained")
        mlflow.log_params(params)
        mlflow.log_param("training_rows", len(X_train_comb))

        model.fit(X_train_comb, y_train_comb)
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

    path = os.path.join(MODELS_DIR, f"{model_name.lower()}_retrained.pkl")
    with open(path, "wb") as f:
        pickle.dump(model, f)

    print(f"[Retrained] MAE={mae}  run_id={run_id}")
    return mae, run_id


def main():
    mlflow.set_tracking_uri(f"file://{os.path.join(BASE_DIR, 'mlruns')}")
    client = MlflowClient()

    meta       = load_meta()
    model_name = meta["best_model"]
    experiment_id = meta["experiment_id"]

    # ── Load datasets ─────────────────────────────────────────────────────
    df_train = pd.read_csv(TRAIN_PATH)
    df_new   = pd.read_csv(NEW_DATA_PATH)
    df_comb  = pd.concat([df_train, df_new], ignore_index=True)

    original_rows = len(df_train)
    new_rows      = len(df_new)
    combined_rows = len(df_comb)

    # Use ONLY original training data for the test set (same split as Task 1)
    X_orig = df_train.drop(columns=["audit_completion_days"])
    y_orig = df_train["audit_completion_days"]
    X_train_orig, X_test, y_train_orig, y_test = train_test_split(
        X_orig, y_orig, test_size=0.2, random_state=42
    )

    # Combined training set (all combined minus the held-out test rows)
    X_comb_all = df_comb.drop(columns=["audit_completion_days"])
    y_comb_all = df_comb["audit_completion_days"]

    # Remove the test-set rows (by index) so we don't leak
    test_indices = X_test.index
    X_train_comb = X_comb_all.drop(index=test_indices, errors="ignore")
    y_train_comb = y_comb_all.drop(index=test_indices, errors="ignore")

    # ── Champion MAE (from meta) ──────────────────────────────────────────
    champion_mae = meta["production_mae"]

    # ── Retrain ───────────────────────────────────────────────────────────
    retrained_mae, retrained_run_id = retrain_on_combined(
        model_name, experiment_id, X_train_comb, y_train_comb, X_test, y_test
    )

    improvement = round(champion_mae - retrained_mae, 4)
    print(f"Champion MAE={champion_mae}  Retrained MAE={retrained_mae}"
          f"  Improvement={improvement}  Threshold={MIN_IMPROVEMENT}")

    # ── Promotion decision ────────────────────────────────────────────────
    if improvement >= MIN_IMPROVEMENT:
        action = "promoted"
        # Register retrained model and move alias
        model_uri = f"runs:/{retrained_run_id}/model"
        mv = mlflow.register_model(model_uri=model_uri, name=REGISTERED_MODEL_NAME)
        new_version = int(mv.version)
        client.set_registered_model_alias(
            name=REGISTERED_MODEL_NAME, alias=ALIAS, version=str(new_version)
        )
        print(f"✅ Promoted retrained model → version {new_version}")
    else:
        action = "kept_champion"
        print("✅ Champion retained — improvement below threshold")

    result = {
        "original_data_rows":      original_rows,
        "new_data_rows":           new_rows,
        "combined_data_rows":      combined_rows,
        "champion_mae":            champion_mae,
        "retrained_mae":           retrained_mae,
        "improvement":             improvement,
        "min_improvement_threshold": MIN_IMPROVEMENT,
        "action":                  action,
        "comparison_metric":       "mae",
    }
    out_path = os.path.join(RESULTS_DIR, "step4_s8.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)

    print(f"\n✅ Task 4 done. Action: {action}")
    print(f"   Results saved → {out_path}")
    return result


if __name__ == "__main__":
    main()
