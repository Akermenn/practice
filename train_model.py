import joblib
from sklearn.ensemble import RandomForestClassifier
from data_generator import simulate_conveyor_data
from config import FEATURES

print("Генерация данных для обучения...")
df = simulate_conveyor_data(duration_hours=5)

df['Fe_Roll_Mean'] = df['Fe_Sensor'].rolling(6).mean()
df['SiO2_Roll_Mean'] = df['SiO2_Sensor'].rolling(6).mean()
df['Fe_Roll_Std'] = df['Fe_Sensor'].rolling(6).std()
df['Si_Fe_Ratio'] = df['SiO2_Roll_Mean'] / (df['Fe_Roll_Mean'] + 0.001)
df.dropna(inplace=True)

X = df[FEATURES]
y = df['Target_Class']

print("Обучение Random Forest...")
model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
model.fit(X, y)

joblib.dump(model, 'models/rf_model.pkl')
print("Модель успешно обучена и сохранена в models/rf_model.pkl")