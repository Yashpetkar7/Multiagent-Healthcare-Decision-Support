import pandas as pd
from agents.data_agent import DataAgent
from agents.diagnosis_agent import DiagnosisAgent
from agents.risk_agent import RiskAgent
from agents.decision_agent import DecisionAgent

df = pd.read_csv('heart.csv')
da = DataAgent(df)
df_clean = da.process()

diag = DiagnosisAgent(df_clean)
res = diag.train_models()
print("Train Results:", res)

risk = RiskAgent(df_clean)
score = risk.fuzzy_risk()
print("Risk Score:", score)

dec = DecisionAgent()
pred = diag.predict(df_clean.head(1).drop('target', axis=1) if 'target' in df_clean.columns else df_clean.head(1))
final, fscore = dec.make_decision(score, 1 if pred['RF'] == 'High Risk' else 0)
print("Final Decision:", final, fscore)
