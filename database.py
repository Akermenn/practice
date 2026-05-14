import os
import datetime
import logging
import pandas as pd
import mysql.connector
from config import DB_CONFIG

logging.basicConfig(
    filename='system_events.log',
    level=logging.INFO,
    format='%(asctime)s - %(message)s',
    encoding='utf-8',
    force=True
)

logging.getLogger('matplotlib').setLevel(logging.WARNING)
logging.getLogger('PIL').setLevel(logging.WARNING)
logging.getLogger('mysql.connector').setLevel(logging.WARNING)

def get_db_connection():
    """Подключение к базе данных MySQL (XAMPP)"""
    return mysql.connector.connect(**DB_CONFIG)


def init_db():
    """Умная инициализация БД. Создает таблицу или добавляет новые колонки без потери данных."""
    try:
        conn = get_db_connection()
        cursor = conn.cursor()

        cursor.execute('''
            CREATE TABLE IF NOT EXISTS system_logs (
                id INT AUTO_INCREMENT PRIMARY KEY,
                timestamp DATETIME,
                fe_raw FLOAT,
                fe_smooth FLOAT,
                sio2_smooth FLOAT,
                predicted_class VARCHAR(50)
            )
        ''')

        new_columns = {
            'confidence': 'FLOAT',
            'is_anomaly': 'BOOLEAN',
            'accuracy_history': 'FLOAT',
            'actual_class': 'VARCHAR(50) DEFAULT NULL'
        }

        for col_name, col_type in new_columns.items():
            cursor.execute(f"SHOW COLUMNS FROM system_logs LIKE '{col_name}'")
            if not cursor.fetchone():
                cursor.execute(f"ALTER TABLE system_logs ADD COLUMN {col_name} {col_type}")
                logging.info(f"Обновление структуры БД: добавлена колонка {col_name}")

        conn.commit()
        conn.close()

    except Exception as e:
        logging.error(f"Ошибка при инициализации БД: {e}")


def insert_log(timestamp, fe_raw, fe_smooth, sio2_smooth, pred_class, conf, is_anomaly, acc):
    """Запись результатов работы ИИ в базу"""
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        query = '''INSERT INTO system_logs 
                   (timestamp, fe_raw, fe_smooth, sio2_smooth, predicted_class, confidence, is_anomaly, accuracy_history)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s)'''
        cursor.execute(query, (timestamp, fe_raw, fe_smooth, sio2_smooth, pred_class, conf, is_anomaly, acc))
        conn.commit()
        conn.close()
    except Exception as e:
        logging.error(f"Ошибка записи в БД: {e}")


def update_actual_class(log_id, actual_class):
    """Механизм Human-in-the-loop: оператор сохраняет истинный класс"""
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("UPDATE system_logs SET actual_class = %s WHERE id = %s", (actual_class, log_id))
        conn.commit()
        conn.close()
        logging.info(f"Оператор скорректировал ID {log_id}: Истинный класс = {actual_class}")
    except Exception as e:
        logging.error(f"Ошибка обновления БД: {e}")


def get_recent_logs(limit=100):
    """Безопасное чтение через курсор, минуя Pandas для предотвращения ошибок"""
    try:
        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)  # Возвращает данные как список словарей
        cursor.execute(f"SELECT * FROM system_logs ORDER BY id DESC LIMIT {limit}")
        rows = cursor.fetchall()
        conn.close()

        return pd.DataFrame(rows) if rows else pd.DataFrame()
    except Exception as e:
        logging.error(f"Ошибка при чтении БД: {e}")
        return pd.DataFrame()


def get_retrain_data():
    try:
        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT * FROM system_logs WHERE actual_class IS NOT NULL AND actual_class != ''")
        rows = cursor.fetchall()
        conn.close()
        return pd.DataFrame(rows) if rows else pd.DataFrame()
    except Exception as e:
        logging.error(f"Ошибка при получении данных для обучения: {e}")
        return pd.DataFrame()


def backup_database():
    """Автоматическое резервное копирование MySQL"""
    backup_dir = "db_backups"
    if not os.path.exists(backup_dir):
        os.makedirs(backup_dir)

    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    backup_file = os.path.join(backup_dir, f"backup_{timestamp}.sql")

    dump_cmd = f"c:\\xampp\\mysql\\bin\\mysqldump.exe -u {DB_CONFIG['user']} {DB_CONFIG['database']} > {backup_file}"
    try:
        os.system(dump_cmd)
        logging.info(f"Создан автоматический бэкап БД: {backup_file}")
        backups = sorted([os.path.join(backup_dir, f) for f in os.listdir(backup_dir)])
        if len(backups) > 7:
            os.remove(backups[0])
            logging.info(f"Удален старый бэкап: {backups[0]}")
    except Exception as e:
        logging.error(f"Ошибка создания бэкапа: {e}")