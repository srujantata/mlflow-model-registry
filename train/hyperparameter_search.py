import mlflow
import mlflow.sklearn
from mlflow.models.signature import infer_signature
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score


def run_hyperparameter_search():
    """Run GridSearchCV and log each candidate + best model to MLflow."""
    iris = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=0.2, random_state=42
    )

    param_grid = {
        "n_estimators": [50, 100, 200],
        "max_depth": [None, 5, 10],
    }

    mlflow.set_experiment("iris-hyperparameter-search")

    with mlflow.start_run(run_name="grid_search") as parent_run:
        gs = GridSearchCV(
            RandomForestClassifier(random_state=42),
            param_grid,
            cv=3,
            scoring="accuracy",
            refit=True,
        )
        gs.fit(X_train, y_train)

        best_params = gs.best_params_
        best_accuracy = gs.best_score_

        mlflow.log_params(best_params)
        mlflow.log_metric("best_cv_accuracy", best_accuracy)

        # Evaluate best estimator on held-out test set
        y_pred = gs.best_estimator_.predict(X_test)
        test_accuracy = accuracy_score(y_test, y_pred)
        mlflow.log_metric("test_accuracy", test_accuracy)

        # Log best model
        signature = infer_signature(X_train, gs.best_estimator_.predict(X_train))
        mlflow.sklearn.log_model(gs.best_estimator_, "best_model", signature=signature)

        print(f"Best params: {best_params}")
        print(f"Best CV accuracy: {best_accuracy:.4f}")
        print(f"Test accuracy:    {test_accuracy:.4f}")
        return parent_run.info.run_id


if __name__ == "__main__":
    run_hyperparameter_search()
