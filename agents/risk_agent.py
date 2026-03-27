import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

class RiskAgent:
    def __init__(self, df=None):
        self.df = df
        self.setup_fuzzy_system()

    def setup_fuzzy_system(self):
        age = ctrl.Antecedent(np.arange(0, 121, 1), 'age')
        chol = ctrl.Antecedent(np.arange(50, 601, 1), 'chol')
        thalach = ctrl.Antecedent(np.arange(50, 221, 1), 'thalach')
        
        risk = ctrl.Consequent(np.arange(0, 101, 1), 'risk')

        age.automf(3)
        chol.automf(3)
        thalach.automf(3)
        
        risk['low'] = fuzz.trimf(risk.universe, [0, 0, 50])
        risk['medium'] = fuzz.trimf(risk.universe, [20, 50, 80])
        risk['high'] = fuzz.trimf(risk.universe, [50, 100, 100])

        rule1 = ctrl.Rule(age['good'] | chol['good'], risk['high'])
        rule2 = ctrl.Rule(age['average'] & chol['average'], risk['medium'])
        rule3 = ctrl.Rule(age['poor'] & chol['poor'], risk['low'])
        
        self.risk_ctrl = ctrl.ControlSystem([rule1, rule2, rule3])
        self.risk_sim = ctrl.ControlSystemSimulation(self.risk_ctrl)

    def calculate_patient_risk(self, patient_data):
        try:
            self.risk_sim.input['age'] = patient_data.get('age', 50)
            self.risk_sim.input['chol'] = patient_data.get('chol', 200)
            self.risk_sim.input['thalach'] = patient_data.get('thalach', 150)
            self.risk_sim.compute()
            return self.risk_sim.output['risk'] / 100.0
        except Exception:
            return 0.5

    def fuzzy_risk(self):
        if self.df is None or self.df.empty:
            return 0.5
        scores = [self.calculate_patient_risk(row) for _, row in self.df.iterrows()]
        return np.mean(scores)
