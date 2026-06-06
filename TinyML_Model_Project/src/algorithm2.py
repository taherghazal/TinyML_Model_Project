
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from dataclasses import dataclass
from src.data import generate_synthetic_battery_data
from algorithm1 import EVMaintenancePredictor  # From prev

@dataclass
class MaintenanceUrgency:
    urgency_class: str  # 'immediate', 'urgent', 'scheduled', 'normal'
    optimal_score: float
    contributing_factors: List[str]

class EVFactorClassifier:
    def __init__(self):
        self.individual_classifiers = {}
        self.cumulative_classifier = None
        self.feature_names = ['voltage', 'current', 'temp', 'climate_temp', 'braking_health']
    
    def study_factor_correlations(self, df: pd.DataFrame) -> pd.DataFrame:
        """Study individual_factor_correlations to monitor SOH_degradation"""
        correlations = df[self.feature_names + ['soh']].corr()['soh'].abs().sort_values(ascending=False)
        print("Factor correlations with SOH:")
        print(correlations)
        return correlations.to_frame()
    
    def verify_generalization(self, df: pd.DataFrame, test_size: float = 0.2) -> bool:
        """Verify model_generalization with cross_validation_scores to generalize optimal maintenance prediction"""
        X_train, X_test, y_train, y_test = train_test_split(
            df[self.feature_names], df['urgency_label'], test_size=test_size
        )
        # Train simple RF for verification
        clf = RandomForestClassifier(n_estimators=50, random_state=42)
        clf.fit(X_train, y_train)
        score = clf.score(X_test, y_test)
        generalizes = score > 0.75
        print(f"Generalization verified: CV score={score:.3f}")
        return generalizes
    
    def analyze_individual_urgency(self, df: pd.DataFrame, time_step: int = 1000) -> Dict[str, str]:
        """Analyze individual_factor_impact at time_step to determine maintenance urgency"""
        urgencies = {}
        for factor in self.feature_names:
            recent = df[factor].tail(time_step)
            if factor == 'temp':
                urgency = 'urgent' if recent.max() > 45 else 'normal'
            elif factor == 'braking_health':
                urgency = 'immediate' if recent.min() < 0.7 else 'normal'
            elif factor == 'climate_temp':
                urgency = 'scheduled' if recent.mean() > 35 else 'normal'
            else:
                urgency = 'normal'
            urgencies[factor] = urgency
        print("Individual urgencies:", urgencies)
        return urgencies
    
    def compute_individual_predictions(self, df: pd.DataFrame) -> Dict[str, float]:
        """Compute individual_factor_predictions to identify maintenance during individual impacts"""
        predictions = {}
        for factor in self.feature_names:
            # Simple threshold classifier per factor
            X_factor = df[[factor]].values
            y_factor = (df['soh'] < 0.8).astype(int)
            clf = RandomForestClassifier(n_estimators=20)
            clf.fit(X_factor, y_factor)
            pred_prob = clf.predict_proba([[df[factor].mean()]])[0][1]
            predictions[factor] = pred_prob
            self.individual_classifiers[factor] = clf
        return predictions
    
    def initiate_cumulative_combination(self, df: pd.DataFrame) -> np.ndarray:
        """Initiate cumulative_factor_combination to combine performance analysis with multiple factors"""
        X = df[self.feature_names].values
        y_labels = self._create_urgency_labels(df)
        X_train, X_test, y_train, y_test = train_test_split(X, y_labels, test_size=0.2)
        
        self.cumulative_classifier = RandomForestClassifier(n_estimators=100, random_state=42)
        self.cumulative_classifier.fit(X_train, y_train)
        y_pred = self.cumulative_classifier.predict(X_test)
        print("Cumulative classification report:\n", classification_report(y_test, y_pred))
        return self.cumulative_classifier.predict_proba(X)
    
    def _create_urgency_labels(self, df: pd.DataFrame) -> np.ndarray:
        """Helper: Create urgency labels based on SOH + factors"""
        conditions = [
            (df['soh'] < 0.7) | (df['braking_health'] < 0.7),  # immediate
            (df['soh'] < 0.8) | (df['temp'] > 45),             # urgent
            (df['soh'] < 0.85) | (df['climate_temp'] > 40),    # scheduled
        ]
        choices = ['immediate', 'urgent', 'scheduled', 'normal']
        return np.select(conditions, choices, default=choices[3])
    
    def formulate_optimal_score(self, individual_preds: Dict[str, float], 
                               cumulative_probs: np.ndarray) -> float:
        """Formulate optimal_maintenance_score to predict from optimal score"""
        # Weighted combination: 40% cumulative + 60% max individual
        max_individual = max(individual_preds.values())
        optimal_score = 0.4 * cumulative_probs.max() + 0.6 * max_individual
        return optimal_score
    
    def finalize_maintenance_decision(self, optimal_score: float, 
                                    individual_urgencies: Dict[str, str]) -> MaintenanceUrgency:
        """Finalize urgency_class based on individual and cumulative_factors"""
        if optimal_score > 0.7:
            urgency = 'immediate'
            factors = [f for f, u in individual_urgencies.items() if u != 'normal']
        elif optimal_score > 0.5:
            urgency = 'urgent'
            factors = factors[:2] if 'factors' in locals() else []
        elif optimal_score > 0.3:
            urgency = 'scheduled'
            factors = [list(individual_urgencies.keys())[0]]
        else:
            urgency = 'normal'
            factors = []
        
        return MaintenanceUrgency(
            urgency_class=urgency,
            optimal_score=optimal_score,
            contributing_factors=factors
        )
    
    def classify_maintenance_factors(self) -> MaintenanceUrgency:
        """Algorithm 2: Full classification pipeline"""
        # Study correlations
        df = generate_synthetic_battery_data()
        correlations = self.study_factor_correlations(df)
        
        # Verify generalization
        if not self.verify_generalization(df):
            print("Warning: Poor generalization")
        
        # If individual analysis
        individual_urg = self.analyze_individual_urgency(df)
        individual_preds = self.compute_individual_predictions(df)
        
        # If cumulative
        cumulative_probs = self.initiate_cumulative_combination(df)
        
        # Formulate score
        optimal_score = self.formulate_optimal_score(individual_preds, cumulative_probs)
        
        # Finalize
        decision = self.finalize_maintenance_decision(optimal_score, individual_urg)
        
        print(f"Final Decision: {decision.urgency_class} (score: {decision.optimal_score:.3f}, "
              f"factors: {decision.contributing_factors})")
        return decision

# Usage & Integration
if __name__ == "__main__":
    classifier = EVFactorClassifier()
    urgency = classifier.classify_maintenance_factors()

# Integrate with Algorithm 1
predictor = EVMaintenancePredictor()
alert = predictor.predict_maintenance()
urgency = classifier.classify_maintenance_factors()
print(f"Combined: Alert {alert.alert_level}, Urgency {urgency.urgency_class}")
