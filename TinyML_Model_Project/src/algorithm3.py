
import numpy as np
import pandas as pd
from typing import List, Tuple, Dict
from sklearn.cluster import KMeans
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from dataclasses import dataclass
from src.data import generate_synthetic_battery_data
from algorithm1 import EVMaintenancePredictor
from algorithm2 import EVFactorClassifier

@dataclass
class PredictionInterval:
    start_cycle: int
    end_cycle: int
    predicted_degradation: float
    alert_triggered: bool
    few_shot_confidence: float

class EVIntervalPredictor:
    def __init__(self, n_support_shots: int = 5, n_intervals: int = 10):
        self.n_support_shots = n_support_shots  # Few-shot minimal samples
        self.n_intervals = n_intervals
        self.few_shot_model = self._init_fewshot_prototype_net()
        self.interval_clusters = None
        
    def _init_fewshot_prototype_net(self) -> nn.Module:
        """Initialize prototype_network for few-shot interval learning"""
        class PrototypeNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = nn.Sequential(
                    nn.Linear(5, 64),  # 5 features
                    nn.ReLU(),
                    nn.Linear(64, 32),
                    nn.ReLU(),
                    nn.Linear(32, 16)  # Embedding dim
                )
            
            def forward(self, x):
                return self.encoder(x)
        
        return PrototypeNet()
    
    def consider_historical_patterns(self, df: pd.DataFrame) -> np.ndarray:
        """Consider historical_degradation_patterns for interval_segmentation"""
        soh = df['soh'].values
        patterns = np.column_stack([
            np.gradient(soh),  # Degradation rate
            np.convolve(soh, np.ones(50)/50, mode='valid'),  # Rolling SOH
            df['cycle'].values[:len(soh)]
        ])
        print("Historical patterns extracted for clustering")
        return patterns
    
    def initialize_interval_monitor(self, patterns: np.ndarray):
        """Initialize interval_boundaries to monitor degradation_over_time"""
        self.interval_clusters = KMeans(n_clusters=self.n_intervals, random_state=42)
        self.interval_clusters.fit(patterns)
        boundaries = np.sort(self.interval_clusters.cluster_centers_[:, -1])  # Cycle-based
        print(f"Initialized {self.n_intervals} intervals: {boundaries[:5]}...")
        return boundaries
    
    def modify_degradation_windows(self, df: pd.DataFrame, boundaries: np.ndarray) -> List[Tuple]:
        """Modify degradation_windows when soh_drop > 0.05 during performance analysis"""
        windows = []
        for i in range(len(boundaries)-1):
            start, end = int(boundaries[i]), int(boundaries[i+1])
            window_df = df[(df['cycle'] >= start) & (df['cycle'] < end)]
            soh_drop = window_df['soh'].iloc[0] - window_df['soh'].iloc[-1]
            if soh_drop > 0.05:  # Threshold
                windows.append((start, end, soh_drop))
        print(f"Modified {len(windows)} high-degradation windows")
        return windows
    
    def maintain_fewshot_support_set(self, df: pd.DataFrame, windows: List[Tuple]) -> torch.Tensor:
        """Maintain support_set during few_shot_adaptation over critical windows"""
        support_X, support_y = [], []
        for start, end, _ in windows[:3]:  # Top 3 critical
            window_df = df[(df['cycle'] >= start) & (df['cycle'] < end)].head(self.n_support_shots)
            X_win = window_df[['voltage', 'current', 'temp', 'climate_temp', 'braking_health']].values
            y_win = (window_df['soh'] < 0.8).astype(float).values  # Binary degradation
            support_X.append(X_win)
            support_y.append(y_win)
        support_X = torch.FloatTensor(np.vstack(support_X))
        support_y = torch.FloatTensor(np.vstack(support_y))
        print(f"Few-shot support set: {support_X.shape[0]} samples")
        return support_X, support_y
    
    def verify_performance_degradation(self, df: pd.DataFrame, threshold: float = 0.1) -> np.ndarray:
        """Verify performance_degradation by rolling_soh_variance from recent data"""
        recent = df.tail(2000)
        soh_var = np.array([recent['soh'][i:i+100].var() for i in range(0, len(recent)-100, 50)])
        verified_degrad = soh_var > threshold
        print(f"Degradation verified in {np.sum(verified_degrad)}/{len(verified_degrad)} windows")
        return verified_degrad
    
    def initiate_fewshot_learning(self, support_X: torch.Tensor, support_y: torch.Tensor) -> Dict:
        """Initiate few_shot_episode based on minimal training samples"""
        dataloader = DataLoader(TensorDataset(support_X, support_y), batch_size=4)
        optimizer = optim.Adam(self.few_shot_model.parameters(), lr=0.01)
        criterion = nn.CrossEntropyLoss()
        
        self.few_shot_model.train()
        for epoch in range(20):  # Few epochs for few-shot
            for batch_X, batch_y in dataloader:
                optimizer.zero_grad()
                embeds = self.few_shot_model(batch_X)
                # Prototype computation (simplified)
                proto_loss = criterion(embeds.mean(0).unsqueeze(0).expand_as(batch_y.float()), batch_y.long())
                proto_loss.backward()
                optimizer.step()
        
        print("Few-shot learning initiated - prototypes updated")
        return {'prototypes': self.few_shot_model(support_X).detach().numpy()}
    
    def update_interval_prototypes(self, new_prototypes: np.ndarray, query_df: pd.DataFrame):
        """Update interval_prototypes as learned_embeddings from few-shot"""
        query_X = query_df[['voltage', 'current', 'temp', 'climate_temp', 'braking_health']].values
        query_embeds = self.few_shot_model(torch.FloatTensor(query_X)).detach().numpy()
        distances = np.linalg.norm(query_embeds - new_prototypes.mean(0), axis=1)
        confidence = 1 / (1 + distances.mean())
        print(f"Prototypes updated, query confidence: {confidence:.3f}")
        return confidence
    
    def trigger_maintenance_alert(self, intervals: List[PredictionInterval], confidence: float) -> List[PredictionInterval]:
        """Trigger maintenance_alert during high_risk_intervals to improve validation"""
        for interv in intervals:
            if interv.predicted_degradation > 0.1 and confidence > 0.7:
                interv.alert_triggered = True
        print(f"Alerts triggered for {sum(i.alert_triggered for i in intervals)} intervals")
        return intervals
    
    def train_validation_samples(self, df: pd.DataFrame, use_alg1: bool = True, use_alg2: bool = True):
        """Train samples using Algorithm1_predictions based on Algorithm2_classifications"""
        if use_alg1:
            alg1 = EVMaintenancePredictor()
            alg1_alert = alg1.predict_maintenance()
        if use_alg2:
            alg2 = EVFactorClassifier()
            alg2_urgency = alg2.classify_maintenance_factors()
        
        # Use alerts as additional features/labels
        df['alg1_level'] = alg1_alert.predicted_interval_days / 90.0
        df['alg2_score'] = alg2_urgency.optimal_score
        print("Cross-algorithm training features added")
    
    def identify_final_intervals(self, df: pd.DataFrame) -> List[PredictionInterval]:
        """Identify final predicted_intervals needed for accurate predictive maintenance"""
        # Full pipeline
        patterns = self.consider_historical_patterns(df)
        boundaries = self.initialize_interval_monitor(patterns)
        windows = self.modify_degradation_windows(df, boundaries)
        
        support_X, support_y = self.maintain_fewshot_support_set(df, windows)
        degrad_verified = self.verify_performance_degradation(df)
        
        prototypes = self.initiate_fewshot_learning(support_X, support_y)
        confidence = self.update_interval_prototypes(prototypes['prototypes'], df.tail(1000))
        
        intervals = []
        for i, (start, end, degrad) in enumerate(windows):
            intervals.append(PredictionInterval(
                start_cycle=start, end_cycle=end,
                predicted_degradation=degrad,
                alert_triggered=False,
                few_shot_confidence=confidence
            ))
        
        intervals = self.trigger_maintenance_alert(intervals, confidence)
        return intervals
    
    def run_interval_prediction(self) -> List[PredictionInterval]:
        """Algorithm 3: Complete interval prediction pipeline"""
        df = generate_synthetic_battery_data(n_samples=20000)
        self.train_validation_samples(df)
        
        final_intervals = self.identify_final_intervals(df)
        print("Final predicted intervals:")
        for interv in final_intervals:
            status = "ALERT" if interv.alert_triggered else "OK"
            print(f"[{interv.start_cycle}-{interv.end_cycle}]: degrad={interv.predicted_degradation:.3f}, "
                  f"conf={interv.few_shot_confidence:.3f} {status}")
        return final_intervals

# Usage
if __name__ == "__main__":
    predictor = EVIntervalPredictor(n_support_shots=5)
    intervals = predictor.run_interval_prediction()
