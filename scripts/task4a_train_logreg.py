"""
Task 4a: Train Logistic Regression
====================================
Обучает LogReg на train, оценивает на test, скорит все данные, сохраняет предсказания и метрики.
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
from pyspark.ml.classification import LogisticRegression


# ── CONFIG ──

SPLITS_DIR = "/opt/airflow/data/splits"
MODEL_DIR = "/opt/airflow/models/logreg"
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
    model = LogisticRegression(
        featuresCol="features_vec",
        labelCol="churn_label",
        maxIter=100,
        regParam=0.01,
        elasticNetParam=0.0,
    )
    fitted_model = model.fit(train_assembled)

    # 4. Предсказание и оценка
    predictions = fitted_model.transform(test_assembled)

    auc_evaluator = BinaryClassificationEvaluator(
        labelCol="churn_label",
        rawPredictionCol="rawPrediction",
        metricName="areaUnderROC",
    )
    auc_roc = auc_evaluator.evaluate(predictions)

    pr_evaluator = BinaryClassificationEvaluator(
        labelCol="churn_label",
        rawPredictionCol="rawPrediction",
        metricName="areaUnderPR",
    )
    auc_pr = pr_evaluator.evaluate(predictions)

    accuracy_evaluator = MulticlassClassificationEvaluator(
        labelCol="churn_label",
        predictionCol="prediction",
        metricName="accuracy",
    )
    accuracy = accuracy_evaluator.evaluate(predictions)

    f1_evaluator = MulticlassClassificationEvaluator(
        labelCol="churn_label",
        predictionCol="prediction",
        metricName="f1",
    )
    f1_score = f1_evaluator.evaluate(predictions)

    precision_evaluator = MulticlassClassificationEvaluator(
        labelCol="churn_label",
        predictionCol="prediction",
        metricName="weightedPrecision",
    )
    precision_score = precision_evaluator.evaluate(predictions)

    recall_evaluator = MulticlassClassificationEvaluator(
        labelCol="churn_label",
        predictionCol="prediction",
        metricName="weightedRecall",
    )
    recall_score = recall_evaluator.evaluate(predictions)

    print(f"ROC-AUC: {auc_roc:.5f}")
    print(f"PR-AUC: {auc_pr:.5f}")
    print(f"Accuracy: {accuracy:.5f}")
    print(f"F1-score: {f1_score:.5f}")
    print(f"Precision: {precision_score:.5f}")
    print(f"Recall: {recall_score:.5f}")

    # 5. Предсказания для всех объектов
    train_preds = fitted_model.transform(train_assembled)
    train_scored = (
        train_preds
        .select(
            F.col("customer_id"),
            F.col("prediction").cast("int").alias("logreg_pred"),
        )
    )
    train_scored = train_scored.toPandas()

    test_scored = (
        predictions
        .select(
            F.col("customer_id"),
            F.col("prediction").cast("int").alias("logreg_pred"),
        )
    )
    test_scored = test_scored.toPandas()

    all_predictions = pd.concat([train_scored, test_scored], ignore_index=True)

    # 6. Сохранение предсказаний и метрик
    pred_path = os.path.join(PREDICTIONS_DIR, "logreg_predictions.parquet")
    all_predictions.to_parquet(pred_path, index=False)
    print(f"Предсказания: {pred_path}")

    metrics = {
        "model_name": "logreg",
        "trained_at": datetime.now().isoformat(),
        "auc_roc": round(auc_roc, 4),
        "auc_pr": round(auc_pr, 4),
        "accuracy": round(accuracy, 4),
        "f1": round(f1_score, 4),
        "precision": round(precision_score, 4),
        "recall": round(recall_score, 4),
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
    print("Task 4a завершён")


if __name__ == "__main__":
    run()