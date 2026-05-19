import mlflow
from mlflow.entities import Experiment
from mlflow.tracking.client import MlflowClient
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
import pytest


# ── helpers ──────────────────────────────────────────────────────────────────

def _fresh_uri(tmp_path):
    """Return a sqlite URI rooted in *tmp_path* and set it as the active URI."""
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    mlflow.set_tracking_uri(uri)
    return uri


# ── tests ─────────────────────────────────────────────────────────────────────

def test_experiment_creation(tmp_path):
    """An MLflow experiment should be created and returned as an Experiment object."""
    _fresh_uri(tmp_path)
    experiment_id = mlflow.create_experiment("test-experiment")
    experiment = mlflow.get_experiment(experiment_id)
    assert isinstance(experiment, Experiment)
    assert experiment.name == "test-experiment"
    assert experiment.experiment_id is not None


def test_run_logging(tmp_path):
    """Parameters and metrics logged inside a run should be retrievable."""
    uri = _fresh_uri(tmp_path)
    experiment_id = mlflow.create_experiment("run-logging-experiment")

    with mlflow.start_run(experiment_id=experiment_id) as run:
        param_value = 1.23
        metric_value = 0.456

        mlflow.log_param("param_name", param_value)
        mlflow.log_metric("metric_name", metric_value, step=0)

    client = MlflowClient(tracking_uri=uri)
    run_info = client.get_run(run.info.run_id)

    # data.params is a dict {key: str_value}
    assert run_info.data.params.get("param_name") == str(param_value)
    # data.metrics is a dict {key: float_value}
    assert abs(run_info.data.metrics.get("metric_name") - metric_value) < 0.001


def test_model_logging(tmp_path):
    """Logging a sklearn model should produce at least one artifact."""
    uri = _fresh_uri(tmp_path)
    experiment_id = mlflow.create_experiment("model-logging-experiment")

    iris = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=0.2
    )

    model = LogisticRegression(max_iter=200)
    model.fit(X_train, y_train)

    with mlflow.start_run(experiment_id=experiment_id) as run:
        mlflow.sklearn.log_model(model, "model")

    client = MlflowClient(tracking_uri=uri)
    # MLflow 3.x with sqlite backend: list_artifacts(run_id) may return empty
    # at the root level; artifacts live under the "model" subdirectory.
    model_artifacts = client.list_artifacts(run.info.run_id, "model")
    assert len(model_artifacts) > 0


def test_metric_history(tmp_path):
    """Logging the same metric twice should produce a history of length 2."""
    uri = _fresh_uri(tmp_path)
    experiment_id = mlflow.create_experiment("metric-history-experiment")

    with mlflow.start_run(experiment_id=experiment_id) as run:
        mlflow.log_metric("metric_name", 0.75, step=0)
        mlflow.log_metric("metric_name", 0.85, step=1)

    client = MlflowClient(tracking_uri=uri)
    history = client.get_metric_history(run.info.run_id, "metric_name")

    assert len(history) == 2
    values = {m.step: m.value for m in history}
    assert abs(values[0] - 0.75) < 0.001
    assert abs(values[1] - 0.85) < 0.001
