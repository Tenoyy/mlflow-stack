import os
os.environ["GIT_PYTHON_REFRESH"] = "quiet"
import json
import torch

print(f"PyTorch version: {torch.__version__}")

os.environ["MLFLOW_TRACKING_URI"] = "http://localhost:5000"
os.environ["AWS_ACCESS_KEY_ID"] = "minioadmin"
os.environ["AWS_SECRET_ACCESS_KEY"] = "minioadmin"
os.environ["MLFLOW_S3_ENDPOINT_URL"] = "http://localhost:9000"
os.environ["AWS_DEFAULT_REGION"] = "us-east-1"

import mlflow
import mlflow.transformers
from transformers import pipeline

mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("sentiment-analysis")

print("\n" + "=" * 60)
print("Loading model from HuggingFace...")
print("=" * 60)

pipe = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english"
)

print("\n" + "=" * 60)
print("Logging model to MLflow...")
print("=" * 60)

serving_input = {
    "inputs": "I love machine learning!"
}
with mlflow.start_run() as run:
    mlflow.log_param("model_name", "distilbert-base-uncased-finetuned-sst-2-english")
    mlflow.log_param("task", "sentiment-analysis")

    #  Явно указываем версии зависимостей
    model_info = mlflow.transformers.log_model(
        transformers_model=pipe,
        artifact_path="model",
        registered_model_name="sentiment-analyzer",
        input_example=serving_input,
        pip_requirements=[
            "torch==2.12.1",
            "transformers==4.46.0",
            "mlflow==2.20.0"
        ]
    )

    print("\n" + "=" * 60)
    print(" Model successfully logged!")
    print("=" * 60)
    print(f"Model URI: {model_info.model_uri}")
    print(f"Run ID: {run.info.run_id}")
    print(f"\n Model registered as: sentiment-analyzer")
    print(f"\n MLflow UI: http://localhost:5000")
    print(f" MinIO Console: http://localhost:9001")
    print("=" * 60)