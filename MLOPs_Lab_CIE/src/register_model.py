"""
Task 2 — Model Versioning
Registers the best model (from Task 1) in the MLflow Model Registry,
captures version + run_id, saves results/step2_s6.json
"""

import os
import json
import mlflow
from mlflow import MlflowClient

BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
REGISTERED_MODEL_NAME = "audittrail-audit-completion-days-predictor"


def load_meta() -> dict:
    meta_path = os.path.join(RESULTS_DIR, "_meta.json")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(
            "Run train.py first — _meta.json not found."
        )
    with open(meta_path) as f:
        return json.load(f)


def load_step1() -> dict:
    path = os.path.join(RESULTS_DIR, "step1_s1.json")
    if not os.path.exists(path):
        raise FileNotFoundError("Run train.py first — step1_s1.json not found.")
    with open(path) as f:
        return json.load(f)


def register_best_model(client: MlflowClient, run_id: str) -> int:
    """Register the model artifact from run_id and return the version number."""
    model_uri = f"runs:/{run_id}/model"
    mv = mlflow.register_model(model_uri=model_uri, name=REGISTERED_MODEL_NAME)
    print(f"Registered model '{REGISTERED_MODEL_NAME}' version {mv.version}  (run {run_id})")
    return int(mv.version)


def main():
    mlflow.set_tracking_uri(f"file://{os.path.join(BASE_DIR, 'mlruns')}")
    client = MlflowClient()

    meta   = load_meta()
    step1  = load_step1()

    run_id  = meta["best_run_id"]
    version = register_best_model(client, run_id)

    # Find source MAE from step1 result
    best_model_name = meta["best_model"]
    best_mae = step1["best_metric_value"]

    # Persist version into meta so downstream scripts can use it
    meta["v1_version"] = version
    meta["v1_run_id"]  = run_id
    with open(os.path.join(RESULTS_DIR, "_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    result = {
        "registered_model_name": REGISTERED_MODEL_NAME,
        "version":               version,
        "run_id":                run_id,
        "source_metric":         "mae",
        "source_metric_value":   best_mae,
    }
    out_path = os.path.join(RESULTS_DIR, "step2_s6.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)

    print(f"\n✅ Task 2 done. Version {version} registered.")
    print(f"   Results saved → {out_path}")
    return result


if __name__ == "__main__":
    main()
