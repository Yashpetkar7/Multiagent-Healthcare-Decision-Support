class DecisionAgent:
    def __init__(self, w_ml=0.4, w_fuzzy=0.6):
        # AHP Style weights
        self.w_ml = w_ml
        self.w_fuzzy = w_fuzzy

    def make_decision(self, fuzzy_score, ml_prediction):
        """
        Calculates final weighted decision based on Fuzzy score (0 to 1) 
        and ML Prediction (0 or 1).
        """
        ml_score = 1.0 if ml_prediction == 1 else 0.0
        
        final_score = (self.w_ml * ml_score) + (self.w_fuzzy * fuzzy_score)
        
        if final_score < 0.35:
            decision = "Low Risk"
        elif final_score < 0.65:
            decision = "Medium Risk"
        else:
            decision = "High Risk"
            
        return decision, final_score
