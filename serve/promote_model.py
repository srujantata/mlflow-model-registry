import mlflow
from mlflow import MlflowClient


def promote_best_model(model_name: str, tracking_uri: str = "http://localhost:5000"):
    """
    Retrieve all versions of *model_name*, find the one with the highest
    accuracy metric, transition it to Production, and archive any existing
    Production version.
    """
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)

    # Collect all registered versions
    versions = client.search_model_versions(f"name='{model_name}'")
    if not versions:
        raise ValueError(f"No versions found for model '{model_name}'")

    best_version = None
    best_accuracy = -1.0

    for mv in versions:
        run_id = mv.run_id
        try:
            run = client.get_run(run_id)
            accuracy = run.data.metrics.get("accuracy", -1.0)
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_version = mv
        except Exception as exc:
            print(f"Could not fetch run {run_id}: {exc}")

    if best_version is None:
        raise RuntimeError("Could not determine best model version.")

    print(f"Promoting version {best_version.version} (accuracy={best_accuracy:.4f}) to Production")

    # Archive any existing Production versions first
    for mv in versions:
        if mv.current_stage == "Production" and mv.version != best_version.version:
            client.transition_model_version_stage(
                name=model_name,
                version=mv.version,
                stage="Archived",
                archive_existing_versions=False,
            )
            print(f"  Archived previous production version {mv.version}")

    # Transition best version to Production
    client.transition_model_version_stage(
        name=model_name,
        version=best_version.version,
        stage="Production",
        archive_existing_versions=True,
    )
    print(f"Version {best_version.version} is now in Production.")
    return best_version


if __name__ == "__main__":
    import os
    model_name = os.getenv("MODEL_NAME", "iris-classifier")
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    promote_best_model(model_name, tracking_uri)
