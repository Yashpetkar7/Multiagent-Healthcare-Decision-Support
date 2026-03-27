"""
AdministratorAgent — Multi-Criteria AHP Decision Framework
Role: Applies Analytic Hierarchy Process (AHP) across four criteria:
Accuracy, Cost, Patient Satisfaction, and Resource Allocation.
Combines all agent outputs into a final weighted decision.
"""
import numpy as np
from agents.risk_agent import RiskAgent


class AdministratorAgent:
    """
    Implements full AHP (Analytic Hierarchy Process) with 4 criteria:
    1. Diagnostic Accuracy (from DoctorAgent ML confidence)
    2. Cost Efficiency (estimated from intervention level)
    3. Patient Satisfaction (inversely proportional to uncertainty)
    4. Resource Allocation (based on triage priority)
    """

    CRITERIA = ['Accuracy', 'Cost', 'Patient Satisfaction', 'Resource Allocation']

    # AHP Pairwise Comparison Matrix (derived from expert judgement)
    # Accuracy vs Cost = 3 (accuracy 3x more important)
    # Accuracy vs Satisfaction = 2
    # Accuracy vs Resources = 4
    # Cost vs Satisfaction = 1/2
    # Cost vs Resources = 2
    # Satisfaction vs Resources = 3
    PAIRWISE_MATRIX = np.array([
        [1,   3,   2,   4],    # Accuracy
        [1/3, 1,   1/2, 2],    # Cost
        [1/2, 2,   1,   3],    # Patient Satisfaction
        [1/4, 1/2, 1/3, 1],    # Resource Allocation
    ])

    def __init__(self):
        self.weights = self._calculate_ahp_weights()
        self.risk_agent = RiskAgent()

    def _calculate_ahp_weights(self):
        """Calculate priority vector from AHP pairwise matrix using eigenvalue method."""
        matrix = self.PAIRWISE_MATRIX
        # Normalize each column, then average each row
        col_sums = matrix.sum(axis=0)
        normalized = matrix / col_sums
        weights = normalized.mean(axis=1)
        return weights

    def get_ahp_weights_dict(self):
        """Return AHP weights as a labelled dictionary."""
        return dict(zip(self.CRITERIA, [round(float(w), 4) for w in self.weights]))

    def _score_accuracy(self, ml_predictions):
        """Score based on ML model confidence (0-1)."""
        rf = ml_predictions.get('RF', {})
        return rf.get('confidence', 0.5)

    def _score_cost(self, triage_result, belief_state):
        """Score cost efficiency (lower intervention = better cost score)."""
        triage = triage_result.get('triage_level', 'ROUTINE')
        dominant_state = max(belief_state, key=belief_state.get)

        if triage == 'ROUTINE' and dominant_state == 'Healthy':
            return 0.9  # Low cost
        elif triage == 'PRIORITY' or dominant_state == 'At-Risk':
            return 0.5  # Medium cost
        else:
            return 0.2  # High cost (URGENT/Critical)

    def _score_satisfaction(self, uncertainty):
        """Patient satisfaction inversely proportional to diagnostic uncertainty."""
        return max(0, 1.0 - uncertainty)

    def _score_resources(self, triage_result):
        """Resource allocation efficiency based on triage level."""
        triage = triage_result.get('triage_level', 'ROUTINE')
        mapping = {'ROUTINE': 0.9, 'PRIORITY': 0.5, 'URGENT': 0.2}
        return mapping.get(triage, 0.5)

    def make_decision(self, ml_predictions, triage_result, belief_state, uncertainty, patient_data=None):
        """
        Final AHP-weighted multi-criteria decision.
        Returns: (decision_label, final_score, criteria_scores, fuzzy_risk)
        """
        scores = {
            'Accuracy': self._score_accuracy(ml_predictions),
            'Cost': self._score_cost(triage_result, belief_state),
            'Patient Satisfaction': self._score_satisfaction(uncertainty),
            'Resource Allocation': self._score_resources(triage_result),
        }

        # Compute fuzzy risk score
        fuzzy_score = 0.5
        if patient_data:
            fuzzy_score = self.risk_agent.calculate_patient_risk(patient_data)
        
        # Weight-adjusted final score (higher = better outcome)
        final_score = sum(self.weights[i] * scores[c] for i, c in enumerate(self.CRITERIA))
        
        # Combine with fuzzy risk (fuzzy_score is 0-1 where higher = more risky)
        # We invert fuzzy so higher outcome score = better
        combined = 0.6 * final_score + 0.4 * (1 - fuzzy_score)

        if combined >= 0.65:
            decision = "Low Risk — Routine Monitoring"
        elif combined >= 0.40:
            decision = "Medium Risk — Priority Follow-up"
        else:
            decision = "High Risk — Immediate Intervention"

        return decision, round(float(combined), 4), scores, round(float(fuzzy_score), 4)

    def generate_reasoning(self, decision, final_score, criteria_scores, fuzzy_score):
        """Generate the AdministratorAgent's reasoning chain."""
        weights = self.get_ahp_weights_dict()
        reasoning = (
            f"[AdministratorAgent] Multi-Criteria AHP Decision Framework:\n"
            f"  AHP Criteria Weights: {weights}\n"
        )
        for criterion, score in criteria_scores.items():
            w = weights[criterion]
            reasoning += f"  - {criterion}: Score={score:.2f}, Weight={w:.2f}, Weighted={score*w:.3f}\n"
        
        reasoning += (
            f"  - Fuzzy Risk Score: {fuzzy_score:.2%}\n"
            f"  - Combined Score: {final_score:.2%}\n"
            f"  - **FINAL DECISION: {decision}**"
        )
        return reasoning
