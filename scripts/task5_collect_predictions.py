"""
Task 5: Collect Predictions → ClickHouse
==========================================
Читает предсказания трёх моделей, объединяет, пишет в ClickHouse.
Собирает метрики → таблица model_metrics. Данные готовы для Grafana.
"""

import os
import json
import pandas as pd
import clickhouse_connect


# ── CONFIG ──

CLICKHOUSE_DB = "fintech"
CLICKHOUSE_USER = "default"
CLICKHOUSE_PASSWORD = ""
CLICKHOUSE_HOST = "clickhouse"
CLICKHOUSE_HTTP_PORT = 8123

PREDICTIONS_DIR = "/opt/airflow/data/predictions"
MODELS_DIR = "/opt/airflow/models"


# ── MAIN ──

def run() -> None:
    # 1. Читаем предсказания моделей
    logreg_preds = pd.read_parquet(os.path.join(PREDICTIONS_DIR, "logreg_predictions.parquet"))
    forest_preds = pd.read_parquet(os.path.join(PREDICTIONS_DIR, "random_forest_predictions.parquet"))
    boosting_preds = pd.read_parquet(os.path.join(PREDICTIONS_DIR, "boosting_predictions.parquet"))

    # 2. Объединяем в одну таблицу
    predictions = (
        logreg_preds
        .merge(forest_preds, on="customer_id", how="outer")
        .merge(boosting_preds, on="customer_id", how="outer")
    )

    # 3. Записываем predictions в ClickHouse
    client = clickhouse_connect.get_client(
        host=CLICKHOUSE_HOST,
        port=CLICKHOUSE_HTTP_PORT,
        username=CLICKHOUSE_USER,
        password=CLICKHOUSE_PASSWORD,
    )

    client.command(f"DROP TABLE IF EXISTS {CLICKHOUSE_DB}.predictions")
    client.command(f"""
        CREATE TABLE {CLICKHOUSE_DB}.predictions(
            customer_id     Int64,
            logreg_pred     Int32,
            forest_pred     Int32,
            boosting_pred   Int32
        ) ENGINE = ReplacingMergeTree()
        ORDER BY customer_id
    """)

    predictions["customer_id"] = predictions["customer_id"].astype("int64")
    predictions["logreg_pred"] = predictions["logreg_pred"].fillna(0).astype("int32")
    predictions["forest_pred"] = predictions["forest_pred"].fillna(0).astype("int32")
    predictions["boosting_pred"] = predictions["boosting_pred"].fillna(0).astype("int32")

    client.insert_df(
        table=f"{CLICKHOUSE_DB}.predictions",
        df=predictions,
    )

    # 4. Собираем метрики моделей → ClickHouse
    metrics_list = []

    for model_dir in ["logreg", "random_forest", "boosting"]:
        metrics_path = os.path.join(MODELS_DIR, model_dir, "metrics.json")
        if os.path.exists(metrics_path):
            with open(metrics_path, "r") as f:
                m = json.load(f)
                metrics_list.append({
                    "model_name": m["model_name"],
                    "trained_at": m["trained_at"],
                    "auc_roc": m["auc_roc"],
                    "auc_pr": m["auc_pr"],
                    "accuracy": m["accuracy"],
                    "f1": m["f1"],
                    "precision": m["precision"],
                    "recall": m["recall"],
                    "train_rows": m["train_rows"],
                    "test_rows": m["test_rows"],
                    "n_features": m["n_features"],
                })
        else:
            print("Файл не найден!")

    metrics_df = pd.DataFrame(metrics_list)

    client.command(f"DROP TABLE IF EXISTS {CLICKHOUSE_DB}.model_metrics")
    client.command(f"""
        CREATE TABLE {CLICKHOUSE_DB}.model_metrics(
            model_name   String,
            trained_at   String,
            auc_roc      Float64,
            auc_pr       Float64,
            accuracy     Float64,
            f1           Float64,
            precision    Float64,
            recall       Float64,
            train_rows   Int64,
            test_rows    Int64,
            n_features   Int64
        ) ENGINE = ReplacingMergeTree()
        ORDER BY (model_name, trained_at)
    """)

    client.insert_df(
        table=f"{CLICKHOUSE_DB}.model_metrics",
        df=metrics_df,
    )

    # 5. Проверка
    models_result = client.query_df(f"""
        SELECT
            sum(logreg_pred) as logreg_churn,
            sum(forest_pred) as forest_churn,
            sum(boosting_pred) as boosting_churn,
            COUNT(*) as total_amount
        FROM {CLICKHOUSE_DB}.predictions FINAL
    """)

    metrics_result = client.query_df(f"""
        SELECT
            model_name, auc_roc, f1, accuracy
        FROM {CLICKHOUSE_DB}.model_metrics FINAL
        ORDER BY auc_roc DESC
    """)

    client.close()
    print("Task 5 завершён")

if __name__ == "__main__":
    run()