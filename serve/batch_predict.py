import os
import mlflow
from mlflow import MlflowClient
from mlflow.models.signature import infer_signature
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
import pandas as pd

# Initialize MLflow client
mlflow.set_tracking_uri("http://localhost:5000")  # Replace with your MLflow tracking URI if not local
client = MlflowClient(tracking_uri="http://localhost:5000")

def load_sample_data():
    iris = load_iris()
    X = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    y = pd.Series(data=iris.target, name='target')
    return pd.concat([X, y], axis=1)

def predict(model_name, model_version=None):
    try:
        model = mlflow.pyfunc.load_model(f"models:/{model_name}/{model_version}")
        print("Model loaded successfully.")
        return model
    except Exception as e:
        print(f"Failed to load the model: {e}")
        raise

def run_batch_prediction(model, input_data):
    try:
        predictions = model.predict(input_data)
        return predictions
    except Exception as e:
        print(f"Failed to make batch predictions: {e}")
        raise

def save_predictions(output_path, data, predictions):
    try:
        # Add predicted class and probability columns
        data['predicted_class'] = predictions.predicted_class
        data['probability'] = predictions.probability
        data.to_csv(output_path, index=False)
        print(f"Predictions saved to {output_path}")
    except Exception as e:
        print(f"Failed to save predictions: {e}")
        raise

def log_mlflow_run(data, model_name, predictions):
    try:
        with mlflow.start_run(experiment_id=client.get_experiment_by_name("iris-batch-predictions").experiment_id):
            mlflow.log_param("model_name", model_name)
            mlflow.log_artifact(data.to_csv(index=False), artifact_path="input_data.csv")
            mlflow.log_artifact(predictions.to_csv(index=False), artifact_path="predictions.csv")
            print(f"MLflow run logged successfully.")
    except Exception as e:
        print(f"Failed to log MLflow run: {e}")
        raise

if __name__ == "__main__":
    # Set environment variables or use sample data if not provided
    DATA_PATH = os.getenv("DATA_PATH", None)
    
    if DATA_PATH is None:
        print("No DATA_PATH set. Generating sample Iris data.")
        input_data = load_sample_data()
    else:
        input_data = pd.read_csv(DATA_PATH)

    # Load the model from MLflow registry
    model_name = "iris-classifier"
    model_version = "Production"  # You might want to dynamically get this from the environment or configuration
    model = predict(model_name, model_version)
    
    # Run batch predictions
    predictions = run_batch_prediction(model, input_data)

    # Define output path for predictions
    output_path = "predictions.csv"
    save_predictions(output_path, input_data, predictions)

    # Log MLflow run
    log_mlflow_run(input_data, model_name, predictions)
