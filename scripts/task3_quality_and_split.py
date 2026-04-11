"""
Task 3: Data Quality Fix + Train/Test Split
=============================================
Проверяем и чистим данные, делаем split, сохраняем parquet + split_info.json.
"""

import os
import json
from datetime import datetime

import clickhouse_connect
import pandas as pd
import numpy as np
from pyspark.sql import SparkSession


# ── CONFIG ──

CLICKHOUSE_HOST = "clickhouse"
CLICKHOUSE_HTTP_PORT = 8123
CLICKHOUSE_USER = "default"
CLICKHOUSE_PASSWORD = ""
CLICKHOUSE_DB = "fintech"

SPLITS_DIR = "/opt/airflow/data/splits"
TEST_SIZE = 0.2
RANDOM_SEED = 42


# ── SPARK ──

def create_spark_session() -> SparkSession:
    return (
        SparkSession.builder
        .appName("task3_quality_and_split")
        .master("local[*]")
        .config("spark.driver.host", "localhost")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )


# ── READ FROM CLICKHOUSE ──

def read_features(client) -> pd.DataFrame:
    features = client.query_df(f"SELECT * FROM {CLICKHOUSE_DB}.features FINAL")
    return features


# ── DATA QUALITY ──

def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df = df.drop_duplicates(subset=["customer_id"], keep="last")
    print(f"Удалено дубликатов: {before - len(df)}")
    return df


def fill_nulls(df: pd.DataFrame) -> pd.DataFrame:
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    object_cols = df.select_dtypes(include=["object"]).columns.tolist()

    for col in numeric_cols:
        n_nulls = df[col].isnull().sum()
        if n_nulls > 0:
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            print(f"  {col}: {n_nulls} NULL → медиана ({median_val:.2f})")

    for col in object_cols:
        n_nulls = df[col].isnull().sum()
        if n_nulls > 0:
            mode_val = df[col].mode()[0]
            df[col] = df[col].fillna(mode_val)
            print(f"  {col}: {n_nulls} NULL → мода ('{mode_val}')")

    return df

def clip_outliers(df: pd.DataFrame) -> pd.DataFrame:
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    clip_cols = [c for c in numeric_cols if c not in ("customer_id", "churn_label")]

    clipped_count = 0
    for col in clip_cols:
        q1 = int(df[col].quantile(0.05))
        q3 = int(df[col].quantile(0.95))
        iqr = q3 - q1

        if iqr == 0:
            continue

        lower = q1 - 3 * iqr
        upper = q3 + 3 * iqr

        n_before = ((df[col] < lower) | (df[col] > upper)).sum()
        if n_before > 0:
            df[col] = df[col].clip(lower=lower, upper=upper)
            clipped_count += n_before
            print(f"  {col}: {n_before} выбросов клипнуто → [{lower:.2f}, {upper:.2f}]")

    print(f"Всего клипнуто значений: {clipped_count}")
    return df

def validate(df: pd.DataFrame) -> None:
    assert len(df) > 0, "Таблица пустая после очистки!"
    assert "churn_label" in df.columns, "Нет колонки churn_label!"
    assert df["churn_label"].nunique() == 2, "churn_label должен иметь 2 класса!"


# ── SPLIT ──

def split_and_save(spark: SparkSession, features: pd.DataFrame) -> dict:
    for col in features.select_dtypes(include=["object"]).columns:
        features[col] = features[col].astype(str)
    for col in features.select_dtypes(include=["bool"]).columns:
        features[col] = features[col].astype(int)

    features_sdf = spark.createDataFrame(features)

    train_sdf, test_sdf = features_sdf.randomSplit(
        [1 - TEST_SIZE, TEST_SIZE],
        seed=RANDOM_SEED,
    )

    train_count = train_sdf.count()
    test_count = test_sdf.count()

    os.makedirs(SPLITS_DIR, exist_ok=True)

    train_path = os.path.join(SPLITS_DIR, "train.parquet")
    test_path = os.path.join(SPLITS_DIR, "test.parquet")

    train_pd = train_sdf.toPandas()
    test_pd = test_sdf.toPandas()

    train_pd.to_parquet(train_path, index=False)
    test_pd.to_parquet(test_path, index=False)
    print(f"Train: {train_path}")
    print(f"Test:  {test_path}")

    feature_columns = [
        c for c in features_sdf.columns
        if c not in ("customer_id", "churn_label")
    ]

    split_info = {
        "created_at": datetime.now().isoformat(),
        "train_path": train_path,
        "test_path": test_path,
        "train_rows": train_count,
        "test_rows": test_count,
        "test_size": TEST_SIZE,
        "random_seed": RANDOM_SEED,
        "target_column": "churn_label",
        "feature_columns": feature_columns,
        "n_features": len(feature_columns),
    }

    split_info_path = os.path.join(SPLITS_DIR, "split_info.json")
    with open(split_info_path, "w", encoding="utf-8") as f:
        json.dump(split_info, f, indent=2, ensure_ascii=False)

    return split_info


# ── MAIN ──

def run() -> None:
    client = clickhouse_connect.get_client(
        host=CLICKHOUSE_HOST,
        port=CLICKHOUSE_HTTP_PORT,
        username=CLICKHOUSE_USER,
        password=CLICKHOUSE_PASSWORD,
    )

    features = read_features(client)
    features = remove_duplicates(features)
    features = fill_nulls(features)
    features = clip_outliers(features)
    validate(features)

    client.close()

    spark = create_spark_session()
    split_and_save(spark, features)
    spark.stop()

    print("Task 3 завершён")


if __name__ == "__main__":
    run()