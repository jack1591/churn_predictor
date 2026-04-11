"""
Task 1: Ingest Raw Data → ClickHouse
=====================================
Читает CSV, эмулирует еженедельный батч, записывает в ClickHouse.
"""

import clickhouse_connect
from datetime import datetime
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.sql import types as T


# ── CONFIG ──

CLICKHOUSE_HOST = "localhost"
CLICKHOUSE_HTTP_PORT = 8123
CLICKHOUSE_USER = "default"
CLICKHOUSE_PASSWORD = ""
CLICKHOUSE_DB = "fintech"

CLICKHOUSE_HOST = "clickhouse"
RAW_CUSTOMERS_CSV = "/opt/airflow/data/customer_data.csv"
RAW_TRANSACTIONS_CSV = "/opt/airflow/data/transactions_data.csv"

BATCH_CUSTOMER_FRACTION = 0.0015
BATCH_DATE = "2025-01-06"


def create_spark_session() -> SparkSession:
    return (
        SparkSession.builder
        .appName("task1_ingest_raw_data")
        .master("local[*]")
        .config("spark.driver.host", "localhost")
        .getOrCreate()
    )


# ── READ CSV ──

def read_csv(spark: SparkSession) -> tuple[DataFrame, DataFrame]:
    customers = spark.read.csv(RAW_CUSTOMERS_CSV, header=True, inferSchema=True)
    transactions = spark.read.csv(RAW_TRANSACTIONS_CSV, header=True, inferSchema=True)
    return customers, transactions


# ── SIMULATE BATCH ──

def simulate_batch(
    customers: DataFrame,
    transactions: DataFrame,
) -> tuple[DataFrame, DataFrame]:
    seed = int(datetime.strptime(BATCH_DATE, "%Y-%m-%d").strftime("%Y%m%d"))

    batch_customers = customers.sample(fraction=BATCH_CUSTOMER_FRACTION, seed=seed)
    batch_customer_ids = batch_customers.select("customer_id")
    batch_transactions = transactions.join(batch_customer_ids, on="customer_id", how="inner")

    return batch_customers, batch_transactions


# ── CLICKHOUSE DDL ──

RAW_CUSTOMERS_DDL = f"""
CREATE TABLE IF NOT EXISTS {CLICKHOUSE_DB}.raw_customers (
    customer_id                   Int64,
    age                           Nullable(Int64),
    gender                        Nullable(String),
    location                      Nullable(String),
    income_bracket                Nullable(String),
    occupation                    Nullable(String),
    education_level               Nullable(String),
    marital_status                Nullable(String),
    household_size                Nullable(Int64),
    acquisition_channel           Nullable(String),
    customer_segment              Nullable(String),
    savings_account               Nullable(UInt8),
    credit_card                   Nullable(UInt8),
    personal_loan                 Nullable(UInt8),
    investment_account            Nullable(UInt8),
    insurance_product             Nullable(UInt8),
    active_products               Nullable(Int64),
    app_logins_frequency          Nullable(Int64),
    feature_usage_diversity       Nullable(Int64),
    bill_payment_user             Nullable(UInt8),
    auto_savings_enabled          Nullable(UInt8),
    credit_utilization_ratio      Nullable(Float64),
    international_transactions    Nullable(Int64),
    failed_transactions           Nullable(Int64),
    tx_count                      Nullable(Int64),
    avg_tx_value                  Nullable(Float64),
    total_tx_volume               Nullable(Int64),
    first_tx                      Nullable(String),
    last_tx                       Nullable(String),
    base_satisfaction             Nullable(Float64),
    tx_satisfaction               Nullable(Float64),
    product_satisfaction          Nullable(Float64),
    satisfaction_score            Nullable(Int64),
    nps_score                     Nullable(Int64),
    last_survey_date              Nullable(String),
    support_tickets_count         Nullable(Int64),
    resolved_tickets_ratio        Nullable(Float64),
    app_store_rating              Nullable(Float64),
    feedback_sentiment            Nullable(String),
    feature_requests              Nullable(String),
    complaint_topics              Nullable(String),
    clv_segment                   Nullable(String),
    monthly_transaction_count     Nullable(Float64),
    average_transaction_value     Nullable(Float64),
    total_transaction_volume      Nullable(Int64),
    transaction_frequency         Nullable(Float64),
    last_transaction_date         Nullable(String),
    preferred_transaction_type    Nullable(String),
    first_transaction_date        Nullable(String),
    weekend_transaction_ratio     Nullable(Float64),
    avg_daily_transactions        Nullable(Float64),
    customer_tenure               Nullable(Float64),
    churn_probability             Nullable(Float64),
    customer_lifetime_value       Nullable(Float64)
) ENGINE = MergeTree()
ORDER BY customer_id
"""

RAW_TRANSACTIONS_DDL = f"""
CREATE TABLE IF NOT EXISTS {CLICKHOUSE_DB}.raw_transactions (
    customer_id     Int64,
    date            Nullable(String),
    amount          Nullable(Int64),
    type            Nullable(String)
) ENGINE = MergeTree()
ORDER BY customer_id
"""


def create_tables(client: clickhouse_connect.driver.Client) -> None:
    client.command(f"CREATE DATABASE IF NOT EXISTS {CLICKHOUSE_DB}")
    client.command(f"DROP TABLE IF EXISTS {CLICKHOUSE_DB}.raw_customers")
    client.command(RAW_CUSTOMERS_DDL)
    client.command(f"DROP TABLE IF EXISTS {CLICKHOUSE_DB}.raw_transactions")
    client.command(RAW_TRANSACTIONS_DDL)
    print("Таблицы созданы ✓")


def spark_to_clickhouse(
    client: clickhouse_connect.driver.Client,
    sdf: DataFrame,
    table: str,
) -> None:
    pdf = sdf.toPandas()

    for col in pdf.select_dtypes(include=["object"]).columns:
        pdf[col] = pdf[col].astype(str)

    client.insert_df(table=f"{CLICKHOUSE_DB}.{table}", df=pdf)

# ── MAIN ──

def run() -> None:
    spark = create_spark_session()

    customers, transactions = read_csv(spark)
    batch_customers, batch_transactions = simulate_batch(customers, transactions)

    client = clickhouse_connect.get_client(
        host=CLICKHOUSE_HOST,
        port=CLICKHOUSE_HTTP_PORT,
        username=CLICKHOUSE_USER,
        password=CLICKHOUSE_PASSWORD,
    )

    create_tables(client)
    spark_to_clickhouse(client, batch_customers, "raw_customers")
    spark_to_clickhouse(client, batch_transactions, "raw_transactions")

    client.close()
    spark.stop()
    print("Task 1 завершён")

if __name__ == "__main__":
    run()