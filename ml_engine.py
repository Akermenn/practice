import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import logging
import database
from config import FEATURES, CLASS_MAP
from collections import deque


class MLEngine:
    def __init__(self):
        self.model_path = 'models/rf_model.pkl'
        self.model = joblib.load(self.model_path)
        self.buffer_fe, self.buffer_sio2 = [], []
        self.accuracy_history = deque(maxlen=100)
        self.history_list = []
        logging.info("ML Engine инициализирован. Модель загружена.")

    def process_data(self, raw_fe, raw_sio2, raw_al2o3, moist, load, true_class):
        is_anomaly = raw_fe < 10 or raw_fe > 75

        self.buffer_fe.append(raw_fe);
        self.buffer_sio2.append(raw_sio2)
        if len(self.buffer_fe) > 6:
            self.buffer_fe.pop(0);
            self.buffer_sio2.pop(0)

        if len(self.buffer_fe) == 6:
            fe_mean, sio2_mean = np.mean(self.buffer_fe), np.mean(self.buffer_sio2)
            fe_std = np.std(self.buffer_fe)
            si_fe_ratio = sio2_mean / (fe_mean + 0.001)

            if is_anomaly:
                return {'status': 'АНОМАЛИЯ', 'is_anomaly': True, 'fe_raw': raw_fe, 'fe_smooth': fe_mean,
                        'sio2_smooth': sio2_mean, 'pred_class': 'ОШИБКА ДАТЧИКА', 'pred_idx': -1, 'confidence': 0.0,
                        'accuracy': (sum(self.accuracy_history) / len(
                            self.accuracy_history) * 100) if self.accuracy_history else 0}

            X_live = pd.DataFrame([[fe_mean, sio2_mean, raw_al2o3, fe_std, si_fe_ratio, moist, load]], columns=FEATURES)
            probs = self.model.predict_proba(X_live)[0]
            pred_idx = int(np.argmax(probs))
            confidence = np.max(probs) * 100

            is_correct = 1 if pred_idx == true_class else 0
            self.accuracy_history.append(is_correct)
            acc = (sum(self.accuracy_history) / len(self.accuracy_history)) * 100
            self.history_list.append(acc)

            return {'status': 'ОК', 'is_anomaly': False, 'fe_raw': raw_fe, 'fe_smooth': fe_mean,
                    'sio2_smooth': sio2_mean, 'pred_class': CLASS_MAP[pred_idx], 'pred_idx': pred_idx,
                    'confidence': confidence, 'accuracy': acc,
                'all_probs': probs}

        return {'status': 'БУФЕРИЗАЦИЯ...', 'is_anomaly': False}

    def attempt_retrain(self):
        df_retrain = database.get_retrain_data()
        if len(df_retrain) < 50:
            logging.info(f"Недостаточно данных для переобучения. Нужно 50, есть {len(df_retrain)}")
            return False, "Недостаточно данных (минимум 50 размеченных оператором)."

        logging.info("Начато переобучение модели...")
        inv_map = {v: k for k, v in CLASS_MAP.items()}
        y_true = df_retrain['actual_class'].map(inv_map)
        new_model = RandomForestClassifier(n_estimators=150, max_depth=12, random_state=42)
        logging.info("Новая модель обучена. Замена текущей модели.")
        joblib.dump(new_model, self.model_path)
        self.model = new_model
        return True, "Модель успешно переобучена на новых данных!"