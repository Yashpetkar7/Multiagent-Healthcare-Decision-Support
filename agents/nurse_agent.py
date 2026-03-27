"""
NurseAgent — Triage & Anomaly Detection
Role: Pre-processes patient vitals, flags anomalies, performs initial triage classification.
Simulates the role of a nurse in the healthcare decision pipeline.
"""
import numpy as np
import pandas as pd


class NurseAgent:
    """Simulates a nurse performing triage and anomaly detection on patient data."""

    # Clinical reference ranges for heart disease dataset features
    NORMAL_RANGES = {
        'age': (20, 80),
        'trestbps': (90, 140),      # Resting blood pressure
        'chol': (125, 250),          # Cholesterol
        'thalach': (100, 190),       # Max heart rate
        'oldpeak': (0, 2.0),         # ST depression
    }

    def __init__(self, df=None):
        self.df = df
        self.triage_log = []

    def process(self, df=None):
        """Clean and preprocess the dataset (backward compatible with old DataAgent)."""
        data = df if df is not None else self.df
        if data is None:
            return None
        data = data.dropna()
        return data

    def triage_patient(self, patient_data: dict) -> dict:
        """
        Perform triage on a single patient.
        Returns triage level and list of flagged anomalies.
        """
        anomalies = []
        severity_score = 0

        for feature, (low, high) in self.NORMAL_RANGES.items():
            val = patient_data.get(feature)
            if val is not None:
                val = float(val)
                if val < low:
                    anomalies.append(f"⚠️ {feature} = {val:.1f} (Below normal range {low}-{high})")
                    severity_score += 1
                elif val > high:
                    anomalies.append(f"🔴 {feature} = {val:.1f} (Above normal range {low}-{high})")
                    severity_score += 2

        # Check critical binary flags
        if patient_data.get('exang', 0) == 1:
            anomalies.append("🔴 Exercise-induced angina detected")
            severity_score += 2
        if patient_data.get('fbs', 0) == 1:
            anomalies.append("⚠️ Fasting blood sugar > 120 mg/dl")
            severity_score += 1

        # Triage classification
        if severity_score >= 5:
            triage_level = "URGENT"
        elif severity_score >= 2:
            triage_level = "PRIORITY"
        else:
            triage_level = "ROUTINE"

        result = {
            'triage_level': triage_level,
            'severity_score': severity_score,
            'anomalies': anomalies,
            'reasoning': self._generate_reasoning(patient_data, anomalies, triage_level)
        }
        self.triage_log.append(result)
        return result

    def _generate_reasoning(self, patient_data, anomalies, triage_level):
        age = patient_data.get('age', 'N/A')
        reasoning = f"[NurseAgent] Patient (Age: {age}) triaged as **{triage_level}**. "
        if anomalies:
            reasoning += f"Flagged {len(anomalies)} anomalies in vitals. "
            reasoning += "Forwarding to DoctorAgent for diagnostic evaluation."
        else:
            reasoning += "All vitals within normal clinical ranges. Routine check recommended."
        return reasoning
