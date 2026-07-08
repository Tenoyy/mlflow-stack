import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
from transformers import pipeline
import mlflow
import pandas as pd
import logging
import uvicorn
import numpy as np

# Настройка переменных окружения для MLflow и MinIO

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["MLFLOW_TRACKING_URI"] = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
os.environ["AWS_ACCESS_KEY_ID"] = os.getenv("AWS_ACCESS_KEY_ID", "minioadmin")
os.environ["AWS_SECRET_ACCESS_KEY"] = os.getenv("AWS_SECRET_ACCESS_KEY", "minioadmin")
os.environ["MLFLOW_S3_ENDPOINT_URL"] = os.getenv("MLFLOW_S3_ENDPOINT_URL", "http://localhost:9000")
os.environ["AWS_DEFAULT_REGION"] = os.getenv("AWS_DEFAULT_REGION", "us-east-1")

# Настройка логирования

# 1 создаём общий FileHandler
file_handler = logging.FileHandler("py_log.log", mode="w")
file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))

# 2 настраиваем корневой логгер (для наших сообщений)
root_logger = logging.getLogger()
root_logger.setLevel(logging.INFO)
root_logger.addHandler(file_handler)

# 3 настраиваем логгеры Uvicorn, чтобы они тоже писали в файл
for logger_name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
    uv_logger = logging.getLogger(logger_name)
    uv_logger.setLevel(logging.INFO)
    uv_logger.addHandler(file_handler)

logger = logging.getLogger(__name__)

# Lifespan: загрузка модели из MLflow при старте

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model

    logger.info("=" * 60)
    logger.info("Loading model from MLflow...")
    logger.info("=" * 60)

    try:
        # Загрузка модели из MLflow через pyfunc
        model_uri = os.getenv("MLFLOW_MODEL_URI", "models:/sentiment-analyzer/latest")
        model = mlflow.pyfunc.load_model(model_uri)

        logger.info(f" Model loaded successfully from: {model_uri}")
        logger.info(f"Model type: {type(model)}")
        logger.info("=" * 60)
    except Exception as e:
        logger.error(f" Failed to load model: {e}")
        raise

    yield

    logger.info("Shutting down...")

# FastAPI приложение

app = FastAPI(
    title="ML Model API",
    description="API для анализа тональности текста (модель из MLflow)",
    version="2.0.0",
    lifespan=lifespan
)

# Модели данных

class BatchTextInput(BaseModel):
    texts: list[str]

# Схема входных данных
class TextInput(BaseModel):
    text: str

# Endpoints

@app.get("/")
def read_root():
    return {"message": "ML Model API with DistilBERT"}

# (Health Check)
@app.get("/health")
def health_check():
    return {
        "status": "OK",
        "model_loaded": model is not None
    }


@app.post("/predict")
def predict_sentiment(data: TextInput):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        input_df = pd.DataFrame({"text": [data.text]})
        predictions = model.predict(input_df)

        logger.info(f"Predictions type: {type(predictions)}")
        logger.info(f"Predictions: {predictions}")

        if isinstance(predictions, pd.DataFrame):
            pred_list = predictions.iloc[:, 0].tolist()
        elif isinstance(predictions, pd.Series):
            pred_list = predictions.tolist()
        else:
            pred_list = list(predictions) if isinstance(predictions, (list, np.ndarray)) else [predictions]

        result = pred_list[0]
        logger.info(f"Result: {result}, type: {type(result)}")

        if isinstance(result, dict):
            label = result.get("label", "UNKNOWN").lower()
            score = float(result.get("score", 0.0))
        elif isinstance(result, (list, np.ndarray)) and len(result) > 0:
            item = result[0]
            if isinstance(item, dict):
                label = item.get("label", "UNKNOWN").lower()
                score = float(item.get("score", 0.0))
            else:
                label = str(item).lower()
                score = 1.0
        else:
            label = str(result).lower()
            score = 1.0

        return {
            "text": data.text,
            "sentiment": label,
            "confidence_score": round(score, 4)
        }

    except Exception as e:
        logger.error(f"Prediction failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/predict_batch")
def predict_batch(data: BatchTextInput):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        input_df = pd.DataFrame({"text": data.texts})
        predictions = model.predict(input_df)

        logger.info(f"Predictions type: {type(predictions)}")
        logger.info(f"Predictions: {predictions}")

        if isinstance(predictions, pd.DataFrame):
            pred_list = predictions.iloc[:, 0].tolist()
        elif isinstance(predictions, pd.Series):
            pred_list = predictions.tolist()
        elif isinstance(predictions, (list, np.ndarray)):
            pred_list = list(predictions)
        else:
            pred_list = [predictions]

        logger.info(f"Pred list: {pred_list}")

        results = []
        for text, pred in zip(data.texts, pred_list):
            logger.info(f"Processing pred: {pred}, type: {type(pred)}")

            if isinstance(pred, dict):
                label = pred.get("label", "UNKNOWN").lower()
                score = float(pred.get("score", 0.0))
            elif isinstance(pred, (list, np.ndarray)) and len(pred) > 0:
                item = pred[0]
                if isinstance(item, dict):
                    label = item.get("label", "UNKNOWN").lower()
                    score = float(item.get("score", 0.0))
                else:
                    label = str(item).lower()
                    score = 1.0
            else:
                label = str(pred).lower()
                score = 1.0

            results.append({
                "text": text,
                "sentiment": label,
                "confidence_score": round(score, 4)
            })

        return results

    except Exception as e:
        logger.error(f"Batch prediction failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")

# Запуск сервера

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
        access_log=True  # включаем access-логи
    )