import numpy as np
import pandas as pd


def simulate_conveyor_data(duration_hours=2, sampling_rate_sec=10):
    n_points = int(duration_hours * 3600 / sampling_rate_sec)
    time_index = pd.date_range(start=pd.Timestamp.now(), periods=n_points, freq=f'{sampling_rate_sec}s')

    t = np.linspace(0, 10 * np.pi, n_points)
    base_signal = 32 + 10 * np.sin(t) + 3 * np.sin(3 * t) + np.random.normal(0, 1, n_points)
    base_signal[int(n_points * 0.45):int(n_points * 0.55)] -= 15

    fe_tot = np.clip(base_signal, 15, 60)
    sio2 = np.clip((90 - fe_tot) * 0.9 + np.random.normal(0, 2, n_points), 5, 80)
    al2o3 = (sio2 * 0.1) + np.random.normal(0, 0.2, n_points)
    moisture = np.clip(al2o3 * 1.5 + np.random.normal(2, 0.5, n_points), 1, 12)
    belt_load = np.clip(2000 + (fe_tot * 10) + np.random.normal(0, 50, n_points), 1000, 3000)

    fe_sensor = fe_tot + np.random.normal(0, 1.5, n_points)
    sio2_sensor = sio2 + np.random.normal(0, 2.0, n_points)

    ore_class = [0 if fe >= 36 else 1 if fe >= 28 else 2 for fe in fe_tot]

    df = pd.DataFrame({
        'Timestamp': time_index, 'Fe_Sensor': fe_sensor, 'SiO2_Sensor': sio2_sensor,
        'Al2O3_Sensor': al2o3, 'Moisture': moisture, 'Belt_Load': belt_load, 'Target_Class': ore_class
    })
    return df