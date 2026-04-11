import sys

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.bash import BashOperator

sys.path.append('/opt/airflow')

from scripts.task1_ingest_raw_data import run as task1_run
from scripts.task2_build_features import run as task2_run
from scripts.task3_quality_and_split import run as task3_run
from scripts.task4a_train_logreg import run as task4a_run
from scripts.task4b_train_forest import run as task4b_run
from scripts.task4c_train_boosting import run as task4c_run
from scripts.task5_collect_predictions import run as task5_run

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

    task1 = PythonOperator(
        task_id = 'ingest_raw_data',
        python_callable = task1_run
    )

    task2 = PythonOperator(
        task_id = 'build_features',
        python_callable = task2_run
    )
    task3 = PythonOperator(
        task_id = 'quality_check_and_split',
        python_callable = task3_run
    )
    
    task4a = PythonOperator(
        task_id='train_logreg',
        python_callable=task4a_run
    )
    task4b = PythonOperator(
        task_id='train_forest',
        python_callable=task4b_run
    )
    task4c = PythonOperator(
        task_id='train_boosting',
        python_callable=task4c_run
    )

    task5 = PythonOperator(
        task_id = 'collect_predictions',
        python_callable = task5_run
    )

    task1>>task2>>task3>>[task4a, task4b, task4c]>>task5