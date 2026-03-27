"""
DoctorAgent — ML-Based Diagnosis with Reasoning Chain
Role: Trains ensemble ML models, makes predictions, and generates a
human-readable diagnostic reasoning chain (simulating a doctor's thought process).
"""
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier


class DoctorAgent:
    """Simulates a doctor performing ML-based diagnosis with explainable reasoning."""

    MODEL_FULL_NAMES = {
        'LR': 'Logistic Regression',
        'RF': 'Random Forest',
        'DT': 'Decision Tree'
    }

    def __init__(self, df=None):
        self.df = df
        self.models = {}
        self.feature_names = []
        if df is not None and 'target' in df.columns:
            self.feature_names = df.drop('target', axis=1).columns.tolist()

    def train_models(self):
        """Train the ML ensemble and return accuracy scores."""
        if self.df is None or 'target' not in self.df.columns:
            return None
        X = self.df.drop('target', axis=1)
        y = self.df['target']

        lr = LogisticRegression(max_iter=1000).fit(X, y)
        rf = RandomForestClassifier(random_state=42).fit(X, y)
        dt = DecisionTreeClassifier(random_state=42).fit(X, y)

        self.models = {'LR': lr, 'RF': rf, 'DT': dt}

        return {
            "LR": lr.score(X, y),
            "RF": rf.score(X, y),
            "DT": dt.score(X, y)
        }

    def predict(self, input_df):
        """Predict risk for a single patient using all models."""
        if not self.models:
            return None
        results = {}
        for key, model in self.models.items():
            pred = model.predict(input_df)[0]
            prob = model.predict_proba(input_df)[0] if hasattr(model, 'predict_proba') else [0.5, 0.5]
            results[key] = {
                'label': "High Risk" if pred == 1 else "Low Risk",
                'confidence': float(max(prob)),
                'raw_prediction': int(pred)
            }
        return results

    def get_feature_importances(self):
        """Return Random Forest feature importances."""
        if 'RF' in self.models:
            importances = self.models['RF'].feature_importances_
            return dict(zip(self.feature_names, importances))
        return {}

    def generate_reasoning(self, predictions, triage_result):
        """Generate a doctor's diagnostic reasoning chain."""
        if not predictions:
            return "[DoctorAgent] Insufficient data for diagnosis."

        rf_result = predictions.get('RF', {})
        label = rf_result.get('label', 'Unknown')
        confidence = rf_result.get('confidence', 0)
        triage = triage_result.get('triage_level', 'ROUTINE')

        # Get top contributing features
        importances = self.get_feature_importances()
        top_features = sorted(importances.items(), key=lambda x: x[1], reverse=True)[:3]
        top_str = ", ".join([f"{f[0]} ({f[1]:.1%})" for f in top_features])

        reasoning = (
            f"[DoctorAgent] Based on ensemble ML analysis across 3 models:\n"
            f"  - Primary diagnosis (Random Forest): **{label}** with {confidence:.1%} confidence.\n"
            f"  - Triage level from NurseAgent: {triage}.\n"
            f"  - Top contributing features: {top_str}.\n"
            f"  - Recommendation: Forward to AIToolAgent for uncertainty quantification via POMDP."
        )
        return reasoning
