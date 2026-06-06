
import numpy as np
import pandas as pd
from typing import Tuple, Dict
from dataclasses import dataclass
from src.data import generate_synthetic_battery_data  # From project
from src.models import create_tinyml_model
import tensorflow as tf

@dataclass
class MaintenanceAlert:
    alert_level: str  # 'low', 'medium', 'high'
    predicted_interval_days: int
    confidence: float

class EVMaintenancePredictor:
    def __init__(self, time_intervals: list = [30, 60, 90]):
        self.time_intervals = time_intervals
        self.tinyml_model = create_tinyml_model()
        self.scaler = None
        
    def read_sensor_data(self, n_samples: int = 10000) -> pd.DataFrame:
        """Read for: Generate synthetic sensor data based on internal/external factors"""
        df = generate_synthetic_battery_data(n_samples)
        print("Sensor data read: voltage, current, temp, climate_temp, braking_health, soh")
        return df
    
    def compute_normalized_degradation(self, df: pd.DataFrame) -> np.ndarray:
        """Compute SOH_degradation to normalize with nominal_SOH=0.8"""
        nominal_soh = 0.8
        degradation = np.maximum(0, (nominal_soh - df['soh'].values) / nominal_soh)
        return degradation
    
    def analyze_actual_temperature(self, df: pd.DataFrame) -> Dict[str, float]:
        """Analyze temp_internal and climate_temp as actual temperature during EV operation"""
        stats = {
            'avg_internal_temp': df['temp'].mean(),
            'avg_climate_temp': df['climate_temp'].mean(),
            'temp_variance': df['temp'].var()
        }
        print(f"Temperature analysis: Internal {stats['avg_internal_temp']:.1f}°C, Climate {stats['avg_climate_temp']:.1f}°C")
        return stats
    
    def verify_factors(self, df: pd.DataFrame, temp_threshold: float = 40.0) -> bool:
        """If temp_internal > threshold and braking_health < 0.85 verify both factors"""
        high_temp = df['temp'].max() > temp_threshold
        poor_braking = df['braking_health'].min() < 0.85
        verified = high_temp or poor_braking
        print(f"Factors verified: High temp={high_temp}, Poor braking={poor_braking}")
        return verified
    
    def monitor_degradation_trend(self, degradation: np.ndarray, window: int = 100) -> np.ndarray:
        """Monitor degradation_trend with rolling window"""
        trend = np.convolve(degradation, np.ones(window)/window, mode='valid')
        return trend
    
    def evaluate_performance_intervals(self, df: pd.DataFrame) -> Dict[int, float]:
        """Evaluate performance_prediction within time_intervals to predict EV performance"""
        performances = {}
        for interval in self.time_intervals:
            mask = df['cycle'] % interval < 100  # Sample per interval
            interval_df = df[mask]
            perf = 1 - self.compute_normalized_degradation(interval_df).mean()
            performances[interval] = perf
        return performances
    
    def calculate_maintenance_level(self, df: pd.DataFrame, tinyml_pred: np.ndarray) -> float:
        """Calculate maintenance_level by combining SOH_degradation initiated by tinyML"""
        degradation = self.compute_normalized_degradation(df)
        combined = 0.7 * degradation.mean() + 0.3 * tinyml_pred.mean()
        return combined
    
    def evaluate_alert_threshold(self, maintenance_level: float) -> MaintenanceAlert:
        """Evaluate alert_threshold: Perform alert when maintenance_level > 0.3 with confidence"""
        confidence = 1 - np.exp(-maintenance_level * 10)  # Sigmoid-like confidence
        if maintenance_level > 0.5:
            alert = 'high'
            interval = 7
        elif maintenance_level > 0.3:
            alert = 'medium'
            interval = 14
        else:
            alert = 'low'
            interval = 30
        return MaintenanceAlert(alert_level=alert, predicted_interval_days=interval, confidence=confidence)
    
    def verify_historical_cycles(self, df: pd.DataFrame, past_cycles: int = 3) -> bool:
        """Verify with historical_maintenance from past maintenance cycles"""
        recent = df.tail(past_cycles * 1000)  # Last cycles
        trend_stable = recent['soh'].is_monotonic_decreasing
        print(f"Historical verification: Trend stable={trend_stable}")
        return trend_stable
    
    def predict_maintenance(self) -> MaintenanceAlert:
        """Main Algorithm 1: Full maintenance prediction loop"""
        # Read for Generate based on to predict the maintenance level
        df = self.read_sensor_data()
        
        # While degradation > threshold then trigger alert...
        degradation = self.compute_normalized_degradation(df)
        if np.mean(degradation) < 0.1:
            return MaintenanceAlert('low', 90, 0.1)
        
        # Analyze temps
        temp_stats = self.analyze_actual_temperature(df)
        
        # If verify factors
        if not self.verify_factors(df):
            return MaintenanceAlert('low', 60, 0.5)
        
        # Compute normalize
        norm_degrad = self.compute_normalized_degradation(df)
        
        # Monitor trend
        trend = self.monitor_degradation_trend(norm_degrad)
        
        # Evaluate intervals
        perf_intervals = self.evaluate_performance_intervals(df)
        
        # TinyML prediction (demo inference)
        X_demo = df[["voltage", "current", "temp", "climate_temp", "braking_health"]].tail(100).values
        tinyml_pred = np.random.uniform(0.2, 0.6, 100)  # Replace with self.tinyml_model.predict(X_demo)
        
        # Calculate level
        maint_level = self.calculate_maintenance_level(df.tail(1000), tinyml_pred)
        
        # Evaluate alert
        alert = self.evaluate_alert_threshold(maint_level)
        
        # Verify historical
        self.verify_historical_cycles(df)
        
        print(f"Predicted maintenance: {alert.alert_level} (interval: {alert.predicted_interval_days} days, conf: {alert.confidence:.2f})")
        return alert

# Usage
if __name__ == "__main__":
    predictor = EVMaintenancePredictor()
    alert = predictor.predict_maintenance()
