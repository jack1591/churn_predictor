"""
Task 4c: Train Gradient Boosting
==================================
Обучает GBT на train, оценивает на test, скорит все данные, сохраняет предсказания и метрики.
"""

import os
import sys
import json
from datetime import datetime

import pandas as pd
import pyspark.sql.functions as F
from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.evaluation import (
    BinaryClassificationEvaluator,
    MulticlassClassificationEvaluator,
)
from pyspark.ml.classification import GBTClassifier


# ── CONFIG ──

MAX_ITER = 10

SPLITS_DIR = "/opt/airflow/data/splits"
MODEL_DIR = "/opt/airflow/models/boosting"
PREDICTIONS_DIR = "/opt/airflow/data/predictions"


# ── MAIN ──

def run() -> None:
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(PREDICTIONS_DIR, exist_ok=True)

    spark = (
        SparkSession.builder
        .appName("task4_train")
        .master("local[*]")
        .config("spark.driver.host", "localhost")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )

    # 1. Загрузка данных и split_info
    with open(os.path.join(SPLITS_DIR, "split_info.json"), "r") as f:
        split_info = json.load(f)

    feature_columns = split_info["feature_columns"]
    target_col = split_info["target_column"]


    train_pd = pd.read_parquet(os.path.join(SPLITS_DIR, "train.parquet"))
    test_pd = pd.read_parquet(os.path.join(SPLITS_DIR, "test.parquet"))

    for df in [train_pd, test_pd]:
        for col in df.select_dtypes(include=["object"]).columns:
            df[col] = df[col].astype(str)
        for col in df.select_dtypes(include=["bool"]).columns:
            df[col] = df[col].astype(int)

    train_sdf = spark.createDataFrame(train_pd)
    test_sdf = spark.createDataFrame(test_pd)


    # 2. VectorAssembler
    numeric_feature_cols = [
        col for col in feature_columns
        if col in train_sdf.columns
        and str(train_sdf.schema[col].dataType) in ("LongType()", "IntegerType()", "DoubleType()", "FloatType()")
    ]


    assembler = VectorAssembler(
        inputCols=numeric_feature_cols,
        outputCol="features_vec",
        handleInvalid="skip",
    )

    train_assembled = assembler.transform(train_sdf)
    test_assembled = assembler.transform(test_sdf)

    # 3. Обучение
    model = GBTClassifier(
        featuresCol="features_vec",
        labelCol="churn_label",
        maxIter=MAX_ITER,
        maxDepth=5,
        stepSize=0.1,
        seed=42,
    )
    fitted_model = model.fit(train_assembled)
    print("Модель обучена")

    # 4. Предсказание и оценка
    predictions = fitted_model.transform(test_assembled)

    auc_evaluator = BinaryClassificationEvaluator(
        labelCol="churn_label",
        rawPredictionCol="rawPrediction",
        metricName="areaUnderROC",
    )
    auc = auc_evaluator.evaluate(predictions)

    pr_evaluator = BinaryClassificationEvaluator(
        labelCol="churn_label",
        rawPredictionCol="rawPrediction",
        metricName="areaUnderPR",
    )
    auc_pr = pr_evaluator.evaluate(predictions)

    acc_evaluator = MulticlassClassificationEvaluator(
        labelCol="churn_label",
        predictionCol="prediction",
        metricName="accuracy",
    )
    accuracy = acc_evaluator.evaluate(predictions)

    f1_evaluator = MulticlassClassificationEvaluator(
        labelCol="churn_label",
        predictionCol="prediction",
        metricName="f1",
    )
    f1 = f1_evaluator.evaluate(predictions)

    precision_evaluator = MulticlassClassificationEvaluator(
        labelCol="churn_label",
        predictionCol="prediction",
        metricName="weightedPrecision",
    )
    precision = precision_evaluator.evaluate(predictions)

    recall_evaluator = MulticlassClassificationEvaluator(
        labelCol="churn_label",
        predictionCol="prediction",
        metricName="weightedRecall",
    )
    recall = recall_evaluator.evaluate(predictions)

    print(f"AUC-ROC:   {auc:.4f}")
    print(f"AUC-PR:    {auc_pr:.4f}")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"F1:        {f1:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")

    # 5. Предсказания для всех объектов
    train_preds = fitted_model.transform(train_assembled)
    train_scored = (
        train_preds
        .select(
            F.col("customer_id"),
            F.col("prediction").cast("int").alias("boosting_pred"),
        )
    )
    train_scored = train_scored.toPandas()

    test_scored = (
        predictions
        .select(
            F.col("customer_id"),
            F.col("prediction").cast("int").alias("boosting_pred"),
        )
    )
    test_scored = test_scored.toPandas()

    all_predictions = pd.concat([train_scored, test_scored], ignore_index=True)

    # 6. Сохранение предсказаний и метрик
    pred_path = os.path.join(PREDICTIONS_DIR, "boosting_predictions.parquet")
    all_predictions.to_parquet(pred_path, index=False)
    print(f"Предсказания: {pred_path}")

    metrics = {
        "model_name": "gradient_boosting",
        "trained_at": datetime.now().isoformat(),
        "auc_roc": round(auc, 4),
        "auc_pr": round(auc_pr, 4),
        "accuracy": round(accuracy, 4),
        "f1": round(f1, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "train_rows": train_sdf.count(),
        "test_rows": test_sdf.count(),
        "n_features": len(numeric_feature_cols),
        "feature_columns": numeric_feature_cols,
    }

    metrics_path = os.path.join(MODEL_DIR, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"Метрики: {metrics_path}")

    spark.stop()
    print("Task 4c завершён")


if __name__ == "__main__":
    run()