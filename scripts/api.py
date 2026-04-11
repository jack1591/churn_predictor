"""
FastAPI: Churn Predictions API
===============================
GET /predict/{customer_id} — возвращает предсказания трёх моделей из ClickHouse.
"""

from fastapi import FastAPI, HTTPException
import clickhouse_connect

app = FastAPI(title="Churn Prediction API")

CLICKHOUSE_HOST = "localhost"
CLICKHOUSE_HTTP_PORT = 8123
CLICKHOUSE_USER = "default"
CLICKHOUSE_PASSWORD = ""
CLICKHOUSE_DB = "fintech"

def get_client():
    return clickhouse_connect.get_client(
        host=CLICKHOUSE_HOST,
        port=CLICKHOUSE_HTTP_PORT,
        username=CLICKHOUSE_USER,
        password=CLICKHOUSE_PASSWORD,
    )


@app.get("/")
def hello_page():
    return "Hello there!"

@app.get("/predict/{customer_id}")
def get_prediction(customer_id: int):
    client = get_client()

    result = client.query(
        f"""
        SELECT customer_id, logreg_pred, forest_pred, boosting_pred
        FROM {CLICKHOUSE_DB}.predictions FINAL
        WHERE customer_id = {{cid:Int64}}
        """,
        parameters={"cid": customer_id},
    )

    client.close()

    if not result.result_rows:
        raise HTTPException(status_code=404, detail=f"Customer {customer_id} not found")

    row = result.result_rows[0]

    return {
        "customer_id": row[0],
        "logreg_pred": row[1],
        "forest_pred": row[2],
        "boosting_pred": row[3],
    }