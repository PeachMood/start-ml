import os
import psycopg2
from dotenv import load_dotenv

def postgres_connection():
    """Устанавливает и возвращает соединение с PostgreSQL."""

    load_dotenv()

    try:

        connection = psycopg2.connect(
            host=os.getenv('db_host'),
            port=os.getenv('db_port'),
            database=os.getenv('db_name'),
            user=os.getenv('db_user'),
            password=os.getenv('db_password'),
        )
    except Exception as exception:
        print("❌ Ошибка при подключении к базе данных.")
        raise exception

    connection.autocommit = True

    return connection
