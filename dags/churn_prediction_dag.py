import sys

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.bash import BashOperator

sys.path.append('/opt/airflow')

from scripts.task1_ingest_raw_data import run as task1_run
from scripts.task2_build_features import run as task2_run
from scripts.task3_quality_and_split import run as task3_run

default_args = {
    'owner': 'airflow',
    'depends_on_past': False,
    'email': ['jack.tag@mail.ru'],
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes = 5)
}

login = 'bezyazychnyy'


with DAG(
    'churn_prediction_{0}_dag'.format(login),
    default_args = default_args,
    start_date = datetime(2026, 4, 10),
    schedule = timedelta(days = 5),
    catchup = False
) as dag:
    """
    task1 = PythonOperator(
        task_id = 'ingest_raw_data',
        python_callable = task1_run
    )

    task2 = PythonOperator(
        task_id = 'build_features',
        python_callable = task2_run
    )
    """
    task3 = PythonOperator(
        task_id = 'quality_check_and_split',
        python_callable = task3_run
    )
    task3