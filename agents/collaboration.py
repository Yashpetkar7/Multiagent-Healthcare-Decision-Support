"""
Multi-Agent Collaboration Engine
Orchestrates the communication between NurseAgent, DoctorAgent, AIToolAgent,
and AdministratorAgent. Generates an LLM-style conversation log.
"""


# Pre-loaded clinical case studies for one-click demonstration
CASE_STUDIES = {
    "Healthy Adult (Routine Check)": {
        'age': 35, 'sex': 1, 'cp': 0, 'trestbps': 120, 'chol': 180,
        'fbs': 0, 'restecg': 0, 'thalach': 170, 'exang': 0,
        'oldpeak': 0.5, 'slope': 1, 'ca': 0, 'thal': 2
    },
    "Borderline Patient (Middle-Aged)": {
        'age': 55, 'sex': 1, 'cp': 2, 'trestbps': 140, 'chol': 260,
        'fbs': 0, 'restecg': 1, 'thalach': 130, 'exang': 0,
        'oldpeak': 1.5, 'slope': 1, 'ca': 1, 'thal': 2
    },
    "High-Risk Emergency (Elderly)": {
        'age': 70, 'sex': 0, 'cp': 3, 'trestbps': 170, 'chol': 350,
        'fbs': 1, 'restecg': 2, 'thalach': 95, 'exang': 1,
        'oldpeak': 3.5, 'slope': 2, 'ca': 3, 'thal': 3
    },
    "Young Athlete (Low Risk)": {
        'age': 28, 'sex': 1, 'cp': 0, 'trestbps': 110, 'chol': 160,
        'fbs': 0, 'restecg': 0, 'thalach': 190, 'exang': 0,
        'oldpeak': 0.0, 'slope': 1, 'ca': 0, 'thal': 1
    },
}


def run_collaboration(patient_data, nurse_agent, doctor_agent, ai_tool_agent, admin_agent, input_df):
    """
    Execute the full multi-agent collaboration pipeline.
    Returns a dict with all results and a conversation log.
    """
    conversation = []

    # Step 1: Nurse performs triage
    conversation.append({
        'agent': '👩‍⚕️ NurseAgent',
        'role': 'Triage & Anomaly Detection',
        'message': "Initiating patient vitals assessment and triage classification..."
    })
    triage = nurse_agent.triage_patient(patient_data)
    conversation.append({
        'agent': '👩‍⚕️ NurseAgent',
        'role': 'Triage & Anomaly Detection',
        'message': triage['reasoning']
    })

    # Step 2: Doctor performs ML diagnosis
    conversation.append({
        'agent': '👨‍⚕️ DoctorAgent',
        'role': 'ML-Based Diagnosis',
        'message': "Received triage report. Running ensemble ML models for diagnostic prediction..."
    })
    ml_predictions = doctor_agent.predict(input_df)
    doctor_reasoning = doctor_agent.generate_reasoning(ml_predictions, triage)
    conversation.append({
        'agent': '👨‍⚕️ DoctorAgent',
        'role': 'ML-Based Diagnosis',
        'message': doctor_reasoning
    })

    # Step 3: AIToolAgent runs POMDP
    conversation.append({
        'agent': '🤖 AIToolAgent',
        'role': 'POMDP Uncertainty Analysis',
        'message': "Integrating NurseAgent triage and DoctorAgent predictions into POMDP belief model..."
    })
    belief_state = ai_tool_agent.update_belief(patient_data, triage, ml_predictions)
    uncertainty = ai_tool_agent.get_uncertainty()
    ai_reasoning = ai_tool_agent.generate_reasoning(belief_state)
    conversation.append({
        'agent': '🤖 AIToolAgent',
        'role': 'POMDP Uncertainty Analysis',
        'message': ai_reasoning
    })

    # Step 4: AdministratorAgent makes final AHP decision
    conversation.append({
        'agent': '🏥 AdministratorAgent',
        'role': 'Multi-Criteria AHP Decision',
        'message': "All agent reports received. Computing AHP-weighted multi-criteria decision..."
    })
    decision, final_score, criteria_scores, fuzzy_score = admin_agent.make_decision(
        ml_predictions, triage, belief_state, uncertainty, patient_data
    )
    admin_reasoning = admin_agent.generate_reasoning(decision, final_score, criteria_scores, fuzzy_score)
    conversation.append({
        'agent': '🏥 AdministratorAgent',
        'role': 'Multi-Criteria AHP Decision',
        'message': admin_reasoning
    })

    return {
        'triage': triage,
        'ml_predictions': ml_predictions,
        'belief_state': belief_state,
        'uncertainty': uncertainty,
        'decision': decision,
        'final_score': final_score,
        'criteria_scores': criteria_scores,
        'fuzzy_score': fuzzy_score,
        'conversation': conversation,
    }
