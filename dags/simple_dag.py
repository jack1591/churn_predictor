from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.bash import BashOperator

default_args = {
    'owner': 'airflow',
    'depends_on_past': False,
    'email': ['jack.tag@mail.ru'],
    'email_on_retry': False,
    'email_on_failure': False,
    'retries': 1,
    'retry_delay': timedelta(minutes = 5)
}

login = 'bezyazychnyy'

with DAG(
    'simple_{0}_dag'.format(login),
    default_args = default_args,
    start_date = datetime(2026, 1, 1),
    schedule = timedelta(minutes = 3),
    catchup = False
) as dag:
    t1 = BashOperator(
        task_id = 'pwd_task',
        bash_command = 'pwd'
    )

    def simple_print(ds):
        print('This is simple python task, logic date output')
        print(ds)


    t2 = PythonOperator(
        task_id = 'simple_ds_task',
        python_callable = simple_print
    )

    t1 >> t2