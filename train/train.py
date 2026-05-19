import os
import sys
import mlflow
import mlflow.sklearn
from mlflow.models.signature import infer_signature
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score


def train_model(n_estimators=100, max_depth=None):
    """Train a RandomForestClassifier on the Iris dataset and log to MLflow."""
    # Load dataset
    iris = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=0.2, random_state=42
    )

    # Read params from env / CLI args
    if len(sys.argv) > 1:
        n_estimators = int(sys.argv[1])
    if len(sys.argv) > 2:
        max_depth = int(sys.argv[2])

    n_estimators = int(os.getenv("N_ESTIMATORS", n_estimators))
    raw_depth = os.getenv("MAX_DEPTH", None)
    if raw_depth is not None:
        max_depth = int(raw_depth)

    mlflow.set_experiment("iris-training")

    with mlflow.start_run() as run:
        # Log parameters
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)

        # Train model
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=42,
        )
        model.fit(X_train, y_train)

        # Evaluate
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        mlflow.log_metric("accuracy", accuracy)

        # Write and log classification report, then clean up
        report = classification_report(y_test, y_pred)
        report_path = "classification_report.txt"
        with open(report_path, "w") as f:
            f.write(report)
        mlflow.log_artifact(report_path)
        os.remove(report_path)

        # Log model
        signature = infer_signature(X_train, model.predict(X_train))
        mlflow.sklearn.log_model(model, "model", signature=signature)

        run_id = run.info.run_id
        model_uri = f"runs:/{run_id}/model"
        print(f"Run ID: {run_id}")
        print(f"Model URI: {model_uri}")
        return run_id, model_uri


if __name__ == "__main__":
    train_model()
