import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import os

def generate_synthetic_battery_data(n_samples=10000, output_path="data/processed/battery_data.csv"):
    np.random.seed(42)
    cycles = np.arange(n_samples)
    voltage = 3.7 + 0.1 * np.sin(cycles / 1000) + np.random.normal(0, 0.05, n_samples)
    current = -1.0 + np.random.normal(0, 0.3, n_samples)
    temp = 25 + 5 * np.sin(cycles / 500) + np.random.normal(0, 2, n_samples)
    capacity = 2.2 * (1 - 0.0001 * cycles + np.random.normal(0, 0.01, n_samples))
    climate_temp = 25 + np.random.normal(0, 10, n_samples)
    braking_health = 0.9 - 0.00005 * cycles + np.random.uniform(-0.05, 0.05, n_samples)

    df = pd.DataFrame({
        'cycle': cycles,
        'voltage': voltage,
        'current': current,
        'temp': temp,
        'capacity': capacity,
        'soh': capacity / 2.2,
        'climate_temp': climate_temp,
        'braking_health': braking_health
    })

    features = ['voltage', 'current', 'temp', 'climate_temp', 'braking_health']
    scaler = StandardScaler()
    df[features] = scaler.fit_transform(df[features])

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Data saved to {output_path}")
    return df

if __name__ == "__main__":
    generate_synthetic_battery_data()
