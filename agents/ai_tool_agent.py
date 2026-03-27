"""
AIToolAgent — POMDP-Based Uncertainty Quantification
Role: Models the patient's true health state as a hidden variable (POMDP)
and computes belief states from noisy clinical observations.
Implements a lightweight Partially Observable Markov Decision Process.
"""
import numpy as np


class AIToolAgent:
    """
    Implements a POMDP (Partially Observable Markov Decision Process) for
    healthcare uncertainty quantification.
    
    States: [Healthy, At-Risk, Critical]
    Observations: Clinical test outcomes (noisy)
    """

    STATES = ['Healthy', 'At-Risk', 'Critical']

    # Transition matrix: P(next_state | current_state)
    # Rows = current state, Cols = next state
    TRANSITION_MATRIX = np.array([
        [0.7, 0.25, 0.05],   # Healthy -> mostly stays healthy
        [0.15, 0.6, 0.25],   # At-Risk -> can improve or worsen
        [0.05, 0.3, 0.65],   # Critical -> mostly stays critical
    ])

    # Observation matrix: P(observation | true_state)
    # observation = [normal_test, borderline_test, abnormal_test]
    OBSERVATION_MATRIX = np.array([
        [0.8, 0.15, 0.05],   # Healthy -> likely normal tests
        [0.2, 0.5, 0.3],     # At-Risk -> mixed test results
        [0.05, 0.2, 0.75],   # Critical -> likely abnormal tests
    ])

    def __init__(self):
        # Uniform prior belief
        self.belief = np.array([1/3, 1/3, 1/3])

    def _classify_observation(self, patient_data, triage_result, ml_predictions):
        """
        Convert raw patient data + agent outputs into a discrete observation index:
        0 = normal, 1 = borderline, 2 = abnormal
        """
        signals = 0
        total = 0

        # Signal from triage
        triage_level = triage_result.get('triage_level', 'ROUTINE')
        if triage_level == 'URGENT':
            signals += 2
        elif triage_level == 'PRIORITY':
            signals += 1
        total += 1

        # Signal from ML prediction
        rf_pred = ml_predictions.get('RF', {})
        if rf_pred.get('label') == 'High Risk':
            signals += 2
        total += 1

        # Signal from vitals
        chol = patient_data.get('chol', 200)
        if float(chol) > 300:
            signals += 2
        elif float(chol) > 250:
            signals += 1
        total += 1

        thalach = patient_data.get('thalach', 150)
        if float(thalach) < 100:
            signals += 2
        elif float(thalach) < 120:
            signals += 1
        total += 1

        ratio = signals / (total * 2) if total > 0 else 0.5

        if ratio < 0.25:
            return 0  # normal
        elif ratio < 0.55:
            return 1  # borderline
        else:
            return 2  # abnormal

    def update_belief(self, patient_data, triage_result, ml_predictions):
        """
        Bayesian belief update step of the POMDP.
        Returns the posterior belief distribution over [Healthy, At-Risk, Critical].
        """
        obs_idx = self._classify_observation(patient_data, triage_result, ml_predictions)

        # Prediction step: B'(s') = sum_s T(s'|s) * B(s)
        predicted_belief = self.TRANSITION_MATRIX.T @ self.belief

        # Update step: B(s') = O(o|s') * B'(s')
        updated = self.OBSERVATION_MATRIX[:, obs_idx] * predicted_belief

        # Normalize
        if updated.sum() > 0:
            self.belief = updated / updated.sum()
        else:
            self.belief = np.array([1/3, 1/3, 1/3])

        return {
            'Healthy': round(float(self.belief[0]), 4),
            'At-Risk': round(float(self.belief[1]), 4),
            'Critical': round(float(self.belief[2]), 4),
        }

    def get_dominant_state(self):
        """Return the most likely state from current belief."""
        idx = np.argmax(self.belief)
        return self.STATES[idx], float(self.belief[idx])

    def get_uncertainty(self):
        """Calculate Shannon entropy as a measure of uncertainty."""
        entropy = -np.sum(self.belief * np.log2(self.belief + 1e-10))
        max_entropy = np.log2(len(self.STATES))
        return round(float(entropy / max_entropy), 4)  # Normalized 0-1

    def generate_reasoning(self, belief_state):
        """Generate AIToolAgent's reasoning chain."""
        dominant, prob = self.get_dominant_state()
        uncertainty = self.get_uncertainty()

        reasoning = (
            f"[AIToolAgent] POMDP Belief State Analysis:\n"
            f"  - Belief Distribution: Healthy={belief_state['Healthy']:.1%}, "
            f"At-Risk={belief_state['At-Risk']:.1%}, Critical={belief_state['Critical']:.1%}\n"
            f"  - Dominant State: **{dominant}** (P={prob:.1%})\n"
            f"  - Uncertainty Index: {uncertainty:.1%} (Shannon Entropy)\n"
            f"  - {'⚠️ HIGH UNCERTAINTY — recommend additional tests.' if uncertainty > 0.7 else '✅ Confidence level acceptable for decision-making.'}\n"
            f"  - Forwarding belief distribution to AdministratorAgent for resource allocation."
        )
        return reasoning
