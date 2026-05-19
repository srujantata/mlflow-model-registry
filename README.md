# mlflow-model-registry

## Overview

This repository demonstrates an end-to-end MLflow workflow for training a scikit-learn model, registering it to the MLflow Model Registry, promoting through Staging → Production lifecycle, and serving via `mlflow models serve`. It includes running MLflow with a PostgreSQL backend + MinIO artifact store using Docker Compose for a production-like local setup.

## Architecture Diagram

```
+-------------------+
|  Training Script    |
|  (train_model.py)   |
+---------+---------+
          |
          v
+---------+---------+
|  MLflow Tracking|
|                 |
+---------+---------+
          |
          v
+---------+---------+
|  MLflow Model Registry|
|                 |
+---------+---------+
          |
          v
+---------+---------+
|  Staging & Production Promotions|
|                 |
+---------+---------+
          |
          v
+---------+---------+
|  mlflow models serve|
|                 |
+-------------------+
```

## What Each File Does

- `train_model.py`: Contains the script for training a scikit-learn model with experiment tracking.
- `Dockerfile`: Defines the Docker image for MLflow with PostgreSQL and MinIO.
- `docker-compose.yml`: Sets up the local environment using Docker Compose, including MLflow, PostgreSQL, and MinIO services.
- `.env`: Environment variables file containing configuration for database and artifact storage.

## Install/Run Steps

1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/mlflow-model-registry.git
   cd mlflow-model-registry
   ```

2. Build and run the Docker containers:
   ```bash
   docker-compose up --build -d
   ```

3. Train a model by running the training script:
   ```bash
   docker exec -it mlflow-trainer python train_model.py
   ```

4. Monitor the MLflow UI at `http://localhost:5000` to view experiment tracking and registered models.

## How Model Promotion Works

1. **Staging**: After a model is trained, it's automatically registered in the Staging stage of the Model Registry.
2. **Promotion**: When the model meets certain criteria (e.g., performance thresholds), you can manually promote it from Staging to Production via the MLflow UI or command line.

## Skills Demonstrated

- End-to-end machine learning workflow with MLflow
- Experiment tracking and versioning
- Model registration and lifecycle management
- Serving models using `mlflow models serve`
- Setting up a production-like local environment with Docker Compose
- Using PostgreSQL as the backend for MLflow tracking
- MinIO as the artifact store

Feel free to fork, modify, and contribute!
