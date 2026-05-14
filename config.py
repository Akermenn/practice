DB_CONFIG = {
    'host': 'localhost',
    'user': 'root',
    'password': '',
    'database': 'ore_db'
}

FEATURES = ['Fe_Roll_Mean', 'SiO2_Roll_Mean', 'Al2O3_Sensor', 'Fe_Roll_Std', 'Si_Fe_Ratio', 'Moisture', 'Belt_Load']
CLASS_MAP = {0: 'БОГАТАЯ', 1: 'РЯДОВАЯ', 2: 'БЕДНАЯ'}
COLORS = {0: '#2ecc71', 1: '#f1c40f', 2: '#e74c3c', -1: '#95a5a6'} # -1 для аномалий