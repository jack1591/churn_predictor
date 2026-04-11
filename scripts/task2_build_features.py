"""
Task 2: Build Features (PySpark) → ClickHouse
===============================================
Читаем сырые данные из ClickHouse, строим признаки, записываем обратно.
"""

import clickhouse_connect
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType, StructField, StringType, IntegerType,
    LongType, DoubleType, BooleanType,
)
from pyspark.ml.feature import StringIndexer
from pyspark.ml import Pipeline


# ── CONFIG ──

CLICKHOUSE_HOST = "clickhouse"
CLICKHOUSE_HTTP_PORT = 8123
CLICKHOUSE_USER = "default"
CLICKHOUSE_PASSWORD = ""
CLICKHOUSE_DB = "fintech"

CATEGORICAL_COLS = [
    "gender", "location", "income_bracket", "occupation",
    "education_level", "marital_status", "acquisition_channel",
    "customer_segment", "feedback_sentiment", "clv_segment",
    "preferred_transaction_type",
]

BOOL_COLS = [
    "savings_account", "credit_card", "personal_loan",
    "investment_account", "insurance_product",
    "bill_payment_user", "auto_savings_enabled",
]

DROP_COLS = [
    *CATEGORICAL_COLS,
    "feature_requests", "complaint_topics",
    "first_tx", "last_tx", "last_survey_date",
    "last_transaction_date", "first_transaction_date",
    "churn_probability",
]

CUSTOMERS_SCHEMA = StructType([
    StructField("customer_id", LongType(), True),
    StructField("age", IntegerType(), True),
    StructField("gender", StringType(), True),
    StructField("location", StringType(), True),
    StructField("income_bracket", StringType(), True),
    StructField("occupation", StringType(), True),
    StructField("education_level", StringType(), True),
    StructField("marital_status", StringType(), True),
    StructField("household_size", IntegerType(), True),
    StructField("acquisition_channel", StringType(), True),
    StructField("customer_segment", StringType(), True),
    StructField("savings_account", BooleanType(), True),
    StructField("credit_card", BooleanType(), True),
    StructField("personal_loan", BooleanType(), True),
    StructField("investment_account", BooleanType(), True),
    StructField("insurance_product", BooleanType(), True),
    StructField("active_products", IntegerType(), True),
    StructField("app_logins_frequency", IntegerType(), True),
    StructField("feature_usage_diversity", IntegerType(), True),
    StructField("bill_payment_user", BooleanType(), True),
    StructField("auto_savings_enabled", BooleanType(), True),
    StructField("credit_utilization_ratio", DoubleType(), True),
    StructField("international_transactions", IntegerType(), True),
    StructField("failed_transactions", IntegerType(), True),
    StructField("tx_count", IntegerType(), True),
    StructField("avg_tx_value", DoubleType(), True),
    StructField("total_tx_volume", LongType(), True),
    StructField("first_tx", StringType(), True),
    StructField("last_tx", StringType(), True),
    StructField("base_satisfaction", DoubleType(), True),
    StructField("tx_satisfaction", DoubleType(), True),
    StructField("product_satisfaction", DoubleType(), True),
    StructField("satisfaction_score", IntegerType(), True),
    StructField("nps_score", IntegerType(), True),
    StructField("last_survey_date", StringType(), True),
    StructField("support_tickets_count", IntegerType(), True),
    StructField("resolved_tickets_ratio", DoubleType(), True),
    StructField("app_store_rating", DoubleType(), True),
    StructField("feedback_sentiment", StringType(), True),
    StructField("feature_requests", StringType(), True),
    StructField("complaint_topics", StringType(), True),
    StructField("clv_segment", StringType(), True),
    StructField("monthly_transaction_count", DoubleType(), True),
    StructField("average_transaction_value", DoubleType(), True),
    StructField("total_transaction_volume", LongType(), True),
    StructField("transaction_frequency", DoubleType(), True),
    StructField("last_transaction_date", StringType(), True),
    StructField("preferred_transaction_type", StringType(), True),
    StructField("first_transaction_date", StringType(), True),
    StructField("weekend_transaction_ratio", DoubleType(), True),
    StructField("avg_daily_transactions", DoubleType(), True),
    StructField("customer_tenure", DoubleType(), True),
    StructField("churn_probability", DoubleType(), True),
    StructField("customer_lifetime_value", DoubleType(), True),
])

TRANSACTIONS_SCHEMA = StructType([
    StructField("customer_id", LongType(), True),
    StructField("date", StringType(), True),
    StructField("amount", LongType(), True),
    StructField("type", StringType(), True),
])


# ── SPARK ──

def create_spark_session() -> SparkSession:
    return (
        SparkSession.builder
        .appName("task2_build_features")
        .master("local[*]")
        .config("spark.driver.host", "localhost")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )


# ── READ FROM CLICKHOUSE ──

def read_from_clickhouse(client) -> tuple:
    raw_customers = client.query_df(f"SELECT * FROM {CLICKHOUSE_DB}.raw_customers")
    raw_transactions = client.query_df(f"SELECT * FROM {CLICKHOUSE_DB}.raw_transactions")

    if "batch_date" in raw_customers.columns:
        raw_customers = raw_customers.drop("batch_date", axis=1)
    if "batch_date" in raw_transactions.columns:
        raw_transactions = raw_transactions.drop("batch_date", axis=1)

    for col in BOOL_COLS:
        raw_customers[col] = raw_customers[col].astype("bool")

    return raw_customers, raw_transactions


# ── TRANSACTION FEATURES ──

def build_tx_features(transactions_sdf: DataFrame) -> DataFrame:
    tx_agg = (
        transactions_sdf
        .groupBy("customer_id")
        .agg(
            F.count("*").alias("tx_total_count"),
            F.sum("amount").alias("tx_total_amount"),
            F.avg("amount").alias("tx_avg_amount"),
            F.stddev("amount").alias("tx_stddev_amount"),
            F.min("amount").alias("tx_min_amount"),
            F.max("amount").alias("tx_max_amount"),
            F.countDistinct("date").alias("tx_active_days"),
            F.countDistinct("type").alias("tx_type_diversity"),
        )
    )

    tx_types = (
        transactions_sdf
        .groupBy("customer_id")
        .pivot("type")
        .agg(F.count(F.col("type")))
        .fillna(0)
    )

    for col_name in tx_types.columns:
        if col_name != "customer_id":
            tx_types = tx_types.withColumnRenamed(
                col_name, f"tx_type_{col_name.lower().replace(' ', '_')}"
            )

    tx_features = tx_agg.join(tx_types, on="customer_id", how="left")
    return tx_features


# ── CUSTOMER FEATURES ──

def build_customer_features(
    customers_sdf: DataFrame,
    churn_threshold: float,
) -> DataFrame:
    customers_feat = customers_sdf.withColumn(
        "churn_label",
        F.when(F.col("churn_probability") >= churn_threshold, 1).otherwise(0).cast("int"),
    )

    indexers = [
        StringIndexer(inputCol=col, outputCol=f"{col}_idx", handleInvalid="keep")
        for col in CATEGORICAL_COLS
    ]
    pipeline = Pipeline(stages=indexers)
    customers_feat = pipeline.fit(customers_feat).transform(customers_feat)

    for col_name in BOOL_COLS:
        customers_feat = customers_feat.withColumn(col_name, F.col(col_name).cast("int"))

    return customers_feat


# ── COMBINE FEATURES ──

def combine_features(
    customers_feat: DataFrame,
    tx_features: DataFrame,
) -> DataFrame:
    features_df = (
        customers_feat
        .drop(*DROP_COLS)
        .join(tx_features, on="customer_id", how="left")
        .fillna(0)
    )
    return features_df


# ── WRITE TO CLICKHOUSE ──

def pandas_dtype_to_ch(dtype: str) -> str:
    s = str(dtype)
    if s in ("int64", "int32"):
        return "Nullable(Int64)"
    elif s in ("float64", "float32"):
        return "Nullable(Float64)"
    elif s == "bool":
        return "Nullable(UInt8)"
    return "Nullable(String)"


def write_features_to_clickhouse(client, features_df: DataFrame) -> None:
    features_pd = features_df.toPandas()

    for col in features_pd.select_dtypes(include=["object"]).columns:
        features_pd[col] = features_pd[col].astype(str)
    for col in features_pd.select_dtypes(include=["bool"]).columns:
        features_pd[col] = features_pd[col].astype(int)

    columns_ddl = []
    for col_name, dtype in features_pd.dtypes.items():
        if col_name == "customer_id":
            columns_ddl.append("    customer_id Int64")
        elif col_name == "churn_label":
            columns_ddl.append("    churn_label UInt8")
        else:
            columns_ddl.append(f"    {col_name} {pandas_dtype_to_ch(dtype)}")

    columns_str = ",\n".join(columns_ddl)
    ddl = f"""
    CREATE TABLE IF NOT EXISTS {CLICKHOUSE_DB}.features (
    {columns_str}
    ) ENGINE = ReplacingMergeTree()
    ORDER BY customer_id
    """

    client.command(f"DROP TABLE IF EXISTS {CLICKHOUSE_DB}.features")
    client.command(ddl)
    client.insert_df(table=f"{CLICKHOUSE_DB}.features", df=features_pd)
    client.command(f"OPTIMIZE TABLE {CLICKHOUSE_DB}.features FINAL")


# ── MAIN ──

def run() -> None:
    spark = create_spark_session()

    client = clickhouse_connect.get_client(
        host=CLICKHOUSE_HOST,
        port=CLICKHOUSE_HTTP_PORT,
        username=CLICKHOUSE_USER,
        password=CLICKHOUSE_PASSWORD,
    )

    raw_customers, raw_transactions = read_from_clickhouse(client)

    churn_threshold = round(raw_customers["churn_probability"].quantile(0.5), 3)
    print(f"Churn threshold (median): {churn_threshold}")

    customers_sdf = spark.createDataFrame(raw_customers, schema=CUSTOMERS_SCHEMA)
    transactions_sdf = spark.createDataFrame(raw_transactions, schema=TRANSACTIONS_SCHEMA)

    tx_features = build_tx_features(transactions_sdf)
    customers_feat = build_customer_features(customers_sdf, churn_threshold)
    features_df = combine_features(customers_feat, tx_features)

    write_features_to_clickhouse(client, features_df)

    client.close()
    spark.stop()
    print("Task 2 завершён")


if __name__ == "__main__":
    run()