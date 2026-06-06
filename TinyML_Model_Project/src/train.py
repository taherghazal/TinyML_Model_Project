import pandas as pd
import numpy as np
from src.data import generate_synthetic_battery_data
from src.models import create_tinyml_model, prepare_fewshot_data
# Note: Full TF training requires pip install

df = generate_synthetic_battery_data()
X = df[["voltage", "current", "temp", "climate_temp", "braking_health"]].values
y = df["soh"].values  # Predict SOH degradation

print("Data shape:", X.shape)
print("Few-shot prep:", prepare_fewshot_data(X, y))

model = create_tinyml_model()
model.summary()  # Model ready for training

print("Project ready. Install TF to train: pip install tensorflow")
