import tempfile
import uuid
import mlflow
import mlflow.sklearn
import pytest
from mlflow import MlflowClient
from mlflow.models.signature import infer_signature
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier


# ── fixture ───────────────────────────────────────────────────────────────────

@pytest.fixture()
def mlflow_client(tmp_path):
    """Fresh SQLite-backed MLflow client for each test."""
    db_path = tmp_path / "registry.db"
    uri = f"sqlite:///{db_path}"
    mlflow.set_tracking_uri(uri)
    client = MlflowClient(tracking_uri=uri)
    yield client
    mlflow.end_run()


# ── helpers ───────────────────────────────────────────────────────────────────

def _unique_name():
    return f"test_model_{uuid.uuid4().hex[:6]}"


def _train_and_register(name):
    """Train a tiny RFC, log + register it, return the ModelVersion."""
    iris = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=0.2, random_state=42
    )
    with mlflow.start_run():
        model = RandomForestClassifier(n_estimators=10, random_state=42)
        model.fit(X_train, y_train)
        signature = infer_signature(X_train, model.predict(X_train))
        mlflow.sklearn.log_model(model, "model", signature=signature)
        run_uri = f"runs:/{mlflow.active_run().info.run_id}/model"
        mv = mlflow.register_model(run_uri, name)
    return mv, X_test, y_test


# ── tests ─────────────────────────────────────────────────────────────────────

def test_model_registration(mlflow_client):
    """Registering a model should produce version 1."""
    name = _unique_name()
    mv, _, _ = _train_and_register(name)
    assert int(mv.version) == 1


def test_stage_transition(mlflow_client):
    """Model version should transition to Staging successfully."""
    name = _unique_name()
    mv, _, _ = _train_and_register(name)

    mlflow_client.transition_model_version_stage(
        name=name,
        version=mv.version,
        stage="Staging",
        archive_existing_versions=True,
    )

    model_info = mlflow_client.get_registered_model(name)
    latest = next(
        (v for v in model_info.latest_versions if v.version == mv.version), None
    )
    assert latest is not None
    assert latest.current_stage == "Staging"


def test_production_promotion(mlflow_client):
    """The second model version should be promotable to Production."""
    name = _unique_name()
    mv1, _, _ = _train_and_register(name)
    mv2, _, _ = _train_and_register(name)

    mlflow_client.transition_model_version_stage(
        name=name,
        version=mv2.version,
        stage="Production",
        archive_existing_versions=True,
    )

    model_info = mlflow_client.get_registered_model(name)
    latest = next(
        (v for v in model_info.latest_versions if v.version == mv2.version), None
    )
    assert latest is not None
    assert latest.current_stage == "Production"


def test_load_registered_model(mlflow_client):
    """Loading a registered model via models:/ URI should produce valid predictions."""
    name = _unique_name()
    mv, X_test, y_test = _train_and_register(name)

    loaded_model = mlflow.pyfunc.load_model(f"models:/{name}/{mv.version}")
    predictions = loaded_model.predict(X_test)
    assert len(predictions) == len(y_test)
