import shap
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

class DiagnosisAgent:
    def __init__(self, df):
        self.df = df
        self.models = {}
        self.X_train = None
        self.feature_names = df.drop('target', axis=1).columns.tolist() if 'target' in df.columns else []

    def train_models(self):
        if 'target' not in self.df.columns:
            return None
        X = self.df.drop('target', axis=1)
        y = self.df['target']
        self.X_train = X

        lr = LogisticRegression(max_iter=1000).fit(X, y)
        rf = RandomForestClassifier(random_state=42).fit(X, y)
        dt = DecisionTreeClassifier(random_state=42).fit(X, y)
        
        self.models['LR'] = lr
        self.models['RF'] = rf
        self.models['DT'] = dt

        return {
            "LR": lr.score(X, y),
            "RF": rf.score(X, y),
            "DT": dt.score(X, y)
        }
        
    def predict(self, input_df):
        if not self.models:
            return None
        return {
            "LR": "High Risk" if self.models['LR'].predict(input_df)[0] == 1 else "Low Risk",
            "RF": "High Risk" if self.models['RF'].predict(input_df)[0] == 1 else "Low Risk",
            "DT": "High Risk" if self.models['DT'].predict(input_df)[0] == 1 else "Low Risk"
        }
        
    def get_feature_importances(self):
        if 'RF' in self.models:
            importances = self.models['RF'].feature_importances_
            return dict(zip(self.feature_names, importances))
        return {}
