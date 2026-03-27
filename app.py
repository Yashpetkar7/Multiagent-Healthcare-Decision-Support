import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
import io
import tempfile
from datetime import datetime
from sklearn.metrics import confusion_matrix, roc_curve, auc, precision_recall_curve
from sklearn.model_selection import train_test_split
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from models import PatientRecord, Base
from agents.nurse_agent import NurseAgent
from agents.doctor_agent import DoctorAgent
from agents.ai_tool_agent import AIToolAgent
from agents.administrator_agent import AdministratorAgent
from agents.collaboration import run_collaboration, CASE_STUDIES

# PDF generation
try:
    from fpdf import FPDF
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False

st.set_page_config(page_title="Pulse.AI — Multi-Agent Healthcare DSS", layout="wide", page_icon="🧬")

# Database
engine = create_engine('sqlite:///patients.db')
Session = sessionmaker(bind=engine)

@st.cache_data
def load_data(file):
    return pd.read_csv(file)

@st.cache_resource
def init_agents(df_raw):
    nurse = NurseAgent(df_raw.copy())
    df_clean = nurse.process()
    doctor = DoctorAgent(df_clean)
    model_results = doctor.train_models()
    return df_clean, nurse, doctor, model_results

@st.cache_data
def get_model_evaluation(_doctor_agent, _df):
    """Compute confusion matrices, ROC, and PR curves (cached)."""
    if 'target' not in _df.columns:
        return None
    X = _df.drop('target', axis=1)
    y = _df['target']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    results = {}
    for name, model in _doctor_agent.models.items():
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else y_pred.astype(float)
        cm = confusion_matrix(y_test, y_pred)
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_auc = auc(fpr, tpr)
        precision, recall, _ = precision_recall_curve(y_test, y_proba)
        results[name] = {
            'cm': cm, 'fpr': fpr, 'tpr': tpr, 'roc_auc': roc_auc,
            'precision': precision, 'recall': recall
        }
    return results

def _sanitize(text):
    """Strip ALL unicode characters that FPDF's default Latin-1 font can't encode."""
    s = str(text)
    # Replace known unicode with ASCII equivalents
    s = s.replace('\u2014', '-').replace('\u2013', '-').replace('\u2018', "'").replace('\u2019', "'")
    s = s.replace('\u201c', '"').replace('\u201d', '"')
    # Strip any remaining non-Latin1 characters (emojis, special symbols)
    return s.encode('latin-1', errors='replace').decode('latin-1')

def generate_pdf_report(patient_name, patient_age, patient_sex, medical_history, symptoms, symptom_flags, triage, ml_preds, belief, uncertainty, decision, score, criteria, fuzzy):
    """Generate a clinical PDF report."""
    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)
    W = 190  # usable width (A4 = 210mm - 2*10mm margins)
    
    def safe_cell(h, txt, **kw):
        pdf.set_x(10)
        pdf.cell(W, h, _sanitize(txt), ln=True, **kw)
    
    def safe_multi(h, txt):
        pdf.set_x(10)
        pdf.multi_cell(W, h, _sanitize(txt))
    
    # Header
    pdf.set_font('Helvetica', 'B', 20)
    safe_cell(15, 'Pulse.AI Clinical Report', align='C')
    pdf.set_font('Helvetica', '', 10)
    safe_cell(8, f'Generated: {datetime.now().strftime("%Y-%m-%d %H:%M")}', align='C')
    pdf.ln(5)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(5)
    
    # Patient Info
    pdf.set_font('Helvetica', 'B', 14)
    safe_cell(10, 'Patient Information')
    pdf.set_font('Helvetica', '', 11)
    safe_cell(7, f'Name: {patient_name}')
    safe_cell(7, f'Age: {patient_age} | Sex: {patient_sex}')
    if medical_history:
        safe_multi(7, f'Medical History: {medical_history}')
    if symptoms:
        safe_multi(7, f'Current Symptoms: {symptoms}')
    pdf.ln(3)
    
    # Symptom Flags
    if symptom_flags:
        pdf.set_font('Helvetica', 'B', 14)
        safe_cell(10, 'NLP Symptom Analysis')
        pdf.set_font('Helvetica', '', 10)
        for flag in symptom_flags:
            safe_multi(6, f'  - {flag}')
        pdf.ln(3)
    
    # NurseAgent
    pdf.set_font('Helvetica', 'B', 14)
    safe_cell(10, 'NurseAgent - Triage Report')
    pdf.set_font('Helvetica', '', 11)
    safe_cell(7, f'Triage Level: {triage["triage_level"]} (Severity: {triage["severity_score"]})')
    for a in triage.get('anomalies', []):
        safe_multi(6, f'  - {a}')
    pdf.ln(3)
    
    # DoctorAgent
    pdf.set_font('Helvetica', 'B', 14)
    safe_cell(10, 'DoctorAgent - ML Diagnosis')
    pdf.set_font('Helvetica', '', 11)
    for m, r in (ml_preds or {}).items():
        safe_cell(7, f'{m}: {r["label"]} (Confidence: {r["confidence"]:.1%})')
    pdf.ln(3)
    
    # AIToolAgent
    pdf.set_font('Helvetica', 'B', 14)
    safe_cell(10, 'AIToolAgent - POMDP Analysis')
    pdf.set_font('Helvetica', '', 11)
    for state, prob in belief.items():
        safe_cell(7, f'{state}: {prob:.1%}')
    safe_cell(7, f'Uncertainty Index: {uncertainty:.0%}')
    pdf.ln(3)
    
    # AdministratorAgent
    pdf.set_font('Helvetica', 'B', 14)
    safe_cell(10, 'AdministratorAgent - AHP Decision')
    pdf.set_font('Helvetica', '', 11)
    for c, s in criteria.items():
        safe_cell(7, f'{c}: {s:.2f}')
    safe_cell(7, f'Fuzzy Risk: {fuzzy:.2%} | AHP Score: {score:.2%}')
    pdf.ln(5)
    
    # Final Decision
    pdf.set_font('Helvetica', 'B', 16)
    safe_cell(12, f'FINAL DECISION: {decision}', align='C')
    pdf.ln(5)
    pdf.set_font('Helvetica', 'I', 9)
    safe_multi(6, 'Disclaimer: This report is generated by Pulse.AI multi-agent ensemble for decision support only. It must be validated by a licensed healthcare professional.')
    
    return pdf.output()

# ---- THEME ----
st.sidebar.title("🧬 Pulse.AI")
st.sidebar.caption("Multi-Agent Healthcare Decision Support")
st.sidebar.markdown("---")

theme = st.sidebar.radio("Theme", ["Dark Mode", "Light Mode"], horizontal=True)
if theme == "Dark Mode":
    st.markdown("""<style>
    .stApp { background-color: #0e1117; color: #fafafa; }
    div[data-testid="stMetricValue"] { color: #f0f2f6; }
    .agent-msg { background: #1a1c23; border-left: 3px solid #636efa; padding: 12px 16px; margin: 8px 0; border-radius: 6px; }
    .agent-name { color: #636efa; font-weight: 700; font-size: 0.9em; }
    .agent-role { color: #888; font-size: 0.75em; }
    .consult-report { background: #1a1c23; padding: 20px; border-radius: 10px; margin: 10px 0; border-left: 4px solid; }
    </style>""", unsafe_allow_html=True)
    pt = "plotly_dark"
else:
    st.markdown("""<style>
    .stApp { background-color: #f7f9fc; color: #101214; }
    div[data-testid="stMetricValue"] { color: #101214; }
    .agent-msg { background: #f0f2f6; border-left: 3px solid #636efa; padding: 12px 16px; margin: 8px 0; border-radius: 6px; }
    .agent-name { color: #636efa; font-weight: 700; font-size: 0.9em; }
    .agent-role { color: #555; font-size: 0.75em; }
    .consult-report { background: #f0f2f6; padding: 20px; border-radius: 10px; margin: 10px 0; border-left: 4px solid; }
    </style>""", unsafe_allow_html=True)
    pt = "plotly_white"

page = st.sidebar.radio("Navigation", [
    "🏠 Dashboard", 
    "📈 Data Analysis", 
    "📊 Model Deep-Dive",
    "🩺 Multi-Agent Diagnosis", 
    "🏥 Clinical Consultation",
    "🏆 Comparative Analysis",
    "📖 System Architecture",
    "🗂️ Patient History"
])
st.sidebar.markdown("---")

file = st.sidebar.file_uploader("Override Dataset (Optional)", type=["csv"])
if file is not None:
    df_raw = load_data(file)
elif os.path.exists("heart.csv"):
    df_raw = load_data("heart.csv")
else:
    df_raw = None

if df_raw is not None:
    with st.spinner("Booting Pulse.AI Multi-Agent System..."):
        df, nurse_agent, doctor_agent, model_results = init_agents(df_raw)
    
    ai_tool_agent = AIToolAgent()
    admin_agent = AdministratorAgent()

    # ===================== DASHBOARD =====================
    if page == "🏠 Dashboard":
        st.title("📊 Pulse.AI — Multi-Agent Dashboard")
        
        # Agent Flow Diagram (Sankey)
        st.markdown("### 🔄 Multi-Agent Data Flow")
        fig_sankey = go.Figure(data=[go.Sankey(
            node=dict(
                pad=20, thickness=25,
                label=["Patient Data", "NurseAgent", "DoctorAgent", "AIToolAgent", "AdminAgent", "Final Decision"],
                color=["#888", "#636efa", "#ef553b", "#00cc96", "#ab63fa", "#ffa15a"],
                x=[0, 0.25, 0.25, 0.5, 0.75, 1.0],
                y=[0.5, 0.2, 0.8, 0.5, 0.5, 0.5]
            ),
            link=dict(
                source=[0, 0, 1, 2, 1, 2, 3, 4],
                target=[1, 2, 3, 3, 4, 4, 4, 5],
                value= [5, 5, 4, 4, 3, 3, 5, 6],
                color= ["rgba(99,110,250,0.3)", "rgba(239,85,59,0.3)", "rgba(0,204,150,0.3)", 
                         "rgba(0,204,150,0.3)", "rgba(171,99,250,0.3)", "rgba(171,99,250,0.3)",
                         "rgba(171,99,250,0.3)", "rgba(255,161,90,0.3)"]
            )
        )])
        fig_sankey.update_layout(title="Agent Collaboration Pipeline", template=pt, height=350, margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(fig_sankey, use_container_width=True)

        st.markdown("### System Architecture")
        st.markdown("""
        <div style="display: flex; justify-content: space-around; text-align: center; flex-wrap: wrap; gap: 10px;">
            <div style="flex:1; min-width:180px; padding:18px; border-radius:12px; border: 1.5px solid #636efa33; background: #636efa0a;">
                <div style="font-size:2em;">👩‍⚕️</div><b>NurseAgent</b><br><small>Triage & Anomaly Detection</small>
            </div>
            <div style="flex:1; min-width:180px; padding:18px; border-radius:12px; border: 1.5px solid #ef553b33; background: #ef553b0a;">
                <div style="font-size:2em;">👨‍⚕️</div><b>DoctorAgent</b><br><small>ML Ensemble Diagnosis</small>
            </div>
            <div style="flex:1; min-width:180px; padding:18px; border-radius:12px; border: 1.5px solid #00cc9633; background: #00cc960a;">
                <div style="font-size:2em;">🤖</div><b>AIToolAgent</b><br><small>POMDP Uncertainty</small>
            </div>
            <div style="flex:1; min-width:180px; padding:18px; border-radius:12px; border: 1.5px solid #ab63fa33; background: #ab63fa0a;">
                <div style="font-size:2em;">🏥</div><b>AdminAgent</b><br><small>AHP Multi-Criteria</small>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("---")
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Records", len(df))
        if 'target' in df.columns:
            c2.metric("High Risk Cases", int(df['target'].sum()))
        c3.metric("ML Models Trained", len(model_results) if model_results else 0)

        if model_results:
            c1, c2 = st.columns(2)
            with c1:
                fig_bar = go.Figure(data=[go.Bar(
                    x=list(model_results.keys()), y=list(model_results.values()),
                    text=[f"{v:.2f}" for v in model_results.values()], textposition='auto',
                    marker_color=['#636efa', '#ef553b', '#00cc96']
                )])
                fig_bar.update_layout(title="DoctorAgent — Model Accuracy", yaxis_range=[0, 1.1], template=pt)
                st.plotly_chart(fig_bar, use_container_width=True)
            with c2:
                if 'target' in df.columns:
                    df_pie = df.copy()
                    df_pie['Status'] = df_pie['target'].astype(str).replace({'1': 'High Risk', '0': 'Low Risk'})
                    fig_pie = px.pie(df_pie, names='Status', title="Population Risk Distribution", hole=0.5,
                                     color_discrete_sequence=["#ef553b", "#636efa"], template=pt)
                    st.plotly_chart(fig_pie, use_container_width=True)

        # AHP Weights
        st.markdown("### AdminAgent — AHP Criteria Weights")
        ahp_w = admin_agent.get_ahp_weights_dict()
        fig_ahp = go.Figure(data=[go.Bar(
            x=list(ahp_w.keys()), y=list(ahp_w.values()),
            text=[f"{v:.2%}" for v in ahp_w.values()], textposition='auto',
            marker_color=['#636efa', '#ffa15a', '#00cc96', '#ab63fa']
        )])
        fig_ahp.update_layout(title="AHP Priority Weights", template=pt, yaxis_title="Weight")
        st.plotly_chart(fig_ahp, use_container_width=True)

    # ===================== DATA ANALYSIS =====================
    elif page == "📈 Data Analysis":
        st.title("📈 Clinical Data Profiling Lab")
        st.dataframe(df.head(15), use_container_width=True)
        st.markdown("---")
        c1, c2 = st.columns(2)
        with c1:
            try:
                ndf = df.apply(pd.to_numeric, errors='coerce').dropna(axis=1, how='all')
                corr = ndf.corr()
                fig_h = go.Figure(data=go.Heatmap(z=corr.values.tolist(), x=corr.columns.tolist(), y=corr.index.tolist(), colorscale='RdBu_r', zmin=-1, zmax=1))
                fig_h.update_layout(title="Feature Correlation Matrix", template=pt, height=500, margin=dict(l=80, r=20, b=80, t=50))
                st.plotly_chart(fig_h, use_container_width=True)
            except Exception:
                st.warning("Could not generate heatmap.")
        with c2:
            fcols = [c for c in df.columns if c.lower() != 'target']
            sel = st.selectbox("Select Feature", fcols)
            try:
                if 'target' in df.columns:
                    dv = df.copy()
                    dv['Risk'] = dv['target'].astype(str).replace({'1': 'High Risk', '0': 'Low Risk'})
                    fig_v = px.violin(dv, y=sel, x="Risk", color="Risk", box=True, points="all", template=pt)
                else:
                    fig_v = px.violin(df, y=sel, box=True, points="all", template=pt)
                st.plotly_chart(fig_v, use_container_width=True)
            except Exception:
                st.error("Error.")

    # ===================== MODEL DEEP-DIVE =====================
    elif page == "📊 Model Deep-Dive":
        st.title("📊 Model Performance Deep-Dive")
        st.markdown("Comprehensive evaluation metrics for each ML model in the DoctorAgent ensemble.")
        
        eval_results = get_model_evaluation(doctor_agent, df)
        if eval_results:
            model_names = {'LR': 'Logistic Regression', 'RF': 'Random Forest', 'DT': 'Decision Tree'}
            
            # Confusion Matrices Row
            st.markdown("### Confusion Matrices")
            cm_cols = st.columns(3)
            for idx, (name, res) in enumerate(eval_results.items()):
                with cm_cols[idx]:
                    cm = res['cm']
                    fig_cm = go.Figure(data=go.Heatmap(
                        z=cm.tolist(), x=['Predicted Low', 'Predicted High'], y=['Actual Low', 'Actual High'],
                        colorscale='Blues', text=cm.tolist(), texttemplate='%{text}', showscale=False
                    ))
                    fig_cm.update_layout(title=f"{model_names.get(name, name)}", template=pt, height=300, margin=dict(l=20, r=20, t=40, b=20))
                    st.plotly_chart(fig_cm, use_container_width=True)

            # ROC Curves
            st.markdown("### ROC Curves (Receiver Operating Characteristic)")
            fig_roc = go.Figure()
            colors = {'LR': '#636efa', 'RF': '#ef553b', 'DT': '#00cc96'}
            for name, res in eval_results.items():
                fig_roc.add_trace(go.Scatter(x=res['fpr'].tolist(), y=res['tpr'].tolist(), mode='lines',
                    name=f"{model_names.get(name, name)} (AUC={res['roc_auc']:.3f})", line=dict(color=colors.get(name, '#888'), width=2)))
            fig_roc.add_trace(go.Scatter(x=[0,1], y=[0,1], mode='lines', name='Random Baseline', line=dict(color='gray', dash='dash')))
            fig_roc.update_layout(title="ROC Comparison", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate", template=pt, height=450)
            st.plotly_chart(fig_roc, use_container_width=True)

            # Precision-Recall Curves
            st.markdown("### Precision-Recall Curves")
            fig_pr = go.Figure()
            for name, res in eval_results.items():
                fig_pr.add_trace(go.Scatter(x=res['recall'].tolist(), y=res['precision'].tolist(), mode='lines',
                    name=model_names.get(name, name), line=dict(color=colors.get(name, '#888'), width=2)))
            fig_pr.update_layout(title="Precision-Recall Comparison", xaxis_title="Recall", yaxis_title="Precision", template=pt, height=450)
            st.plotly_chart(fig_pr, use_container_width=True)
            
            # Feature Importance
            st.markdown("### Feature Importance (Random Forest)")
            imp = doctor_agent.get_feature_importances()
            if imp:
                df_imp = pd.DataFrame({'Feature': list(imp.keys()), 'Importance': list(imp.values())}).sort_values('Importance', ascending=True)
                fig_imp = px.bar(df_imp, x='Importance', y='Feature', orientation='h', template=pt, color='Importance', color_continuous_scale='Purples')
                st.plotly_chart(fig_imp, use_container_width=True)
        else:
            st.warning("Model evaluation requires a 'target' column.")

    # ===================== MULTI-AGENT DIAGNOSIS =====================
    elif page == "🩺 Multi-Agent Diagnosis":
        st.title("🩺 Multi-Agent Collaborative Diagnosis")
        st.markdown("Watch **4 specialized agents** collaborate in real-time.")
        
        st.markdown("### 📋 Quick Case Studies")
        case_cols = st.columns(len(CASE_STUDIES))
        selected_case = None
        for i, (name, data) in enumerate(CASE_STUDIES.items()):
            if case_cols[i].button(f"📄 {name}", use_container_width=True):
                selected_case = data

        st.markdown("---")
        feature_cols = [c for c in df.columns if c.lower() != 'target']
        
        with st.form("diagnosis_form"):
            st.subheader("Patient Vitals Input")
            cols = st.columns(4)
            user_inputs = {}
            for i, cn in enumerate(feature_cols):
                dv = selected_case.get(cn) if selected_case else None
                try:
                    mn, mx = float(df[cn].min()), float(df[cn].max())
                    mv = float(dv) if dv is not None else float(df[cn].mean())
                    if len(df[cn].unique()) <= 5:
                        opts = sorted(list(df[cn].dropna().unique()))
                        ix = opts.index(mv) if mv in opts else 0
                        user_inputs[cn] = cols[i%4].selectbox(f"{cn}", opts, index=ix)
                    else:
                        user_inputs[cn] = cols[i%4].number_input(f"{cn}", min_value=mn, max_value=mx, value=mv)
                except:
                    user_inputs[cn] = cols[i%4].text_input(f"{cn}", value=str(df[cn].iloc[0]))
            submit = st.form_submit_button("🚀 Launch Multi-Agent Collaboration")

        if submit:
            idf = pd.DataFrame([user_inputs])
            for col in idf.columns:
                idf[col] = pd.to_numeric(idf[col], errors='coerce')
            results = run_collaboration(user_inputs, nurse_agent, doctor_agent, ai_tool_agent, admin_agent, idf)

            st.markdown("---")
            st.markdown("### 💬 Agent Collaboration Log")
            for msg in results['conversation']:
                st.markdown(f"""<div class="agent-msg"><span class="agent-name">{msg['agent']}</span>
                <span class="agent-role"> — {msg['role']}</span><br><span style="white-space:pre-wrap;">{msg['message']}</span></div>""", unsafe_allow_html=True)

            st.markdown("---")
            st.markdown("### 📊 Multi-Agent Verdict")
            rc1, rc2, rc3 = st.columns(3)
            t = results['triage']
            tc = {'URGENT':'#ff4b4b','PRIORITY':'#ffa100','ROUTINE':'#21c354'}.get(t['triage_level'],'#888')
            rc1.markdown(f"<div style='text-align:center;padding:16px;border-radius:10px;border:2px solid {tc};'><small>NurseAgent Triage</small><h2 style='color:{tc};margin:0;'>{t['triage_level']}</h2></div>", unsafe_allow_html=True)
            b = results['belief_state']
            ds = max(b, key=b.get)
            rc2.markdown(f"<div style='text-align:center;padding:16px;border-radius:10px;border:2px solid #00cc96;'><small>AIToolAgent POMDP</small><h2 style='color:#00cc96;margin:0;'>{ds}</h2><small>Uncertainty: {results['uncertainty']:.0%}</small></div>", unsafe_allow_html=True)
            d = results['decision']
            dc = '#ff4b4b' if 'High' in d else '#ffa100' if 'Medium' in d else '#21c354'
            lbl = d.split('—')[0].strip() if '—' in d else d
            sub = d.split('—')[1].strip() if '—' in d else ''
            rc3.markdown(f"<div style='text-align:center;padding:16px;border-radius:10px;border:2px solid {dc};'><small>AdminAgent (AHP)</small><h2 style='color:{dc};margin:0;'>{lbl}</h2><small>{sub}</small></div>", unsafe_allow_html=True)

            v1, v2, v3 = st.columns(3)
            with v1:
                fig_b = go.Figure(data=[go.Bar(x=list(b.keys()),y=list(b.values()),text=[f"{v:.1%}" for v in b.values()],textposition='auto',marker_color=['#21c354','#ffa100','#ff4b4b'])])
                fig_b.update_layout(yaxis_range=[0,1],template=pt,height=300,title="POMDP Belief",margin=dict(l=20,r=20,t=40,b=20))
                st.plotly_chart(fig_b, use_container_width=True)
            with v2:
                cs = results['criteria_scores']
                fig_c = go.Figure(data=[go.Bar(x=list(cs.keys()),y=list(cs.values()),text=[f"{v:.2f}" for v in cs.values()],textposition='auto',marker_color=['#636efa','#ffa15a','#00cc96','#ab63fa'])])
                fig_c.update_layout(yaxis_range=[0,1],template=pt,height=300,title="AHP Criteria",margin=dict(l=20,r=20,t=40,b=20))
                st.plotly_chart(fig_c, use_container_width=True)
            with v3:
                try:
                    nc = df.select_dtypes(include=[np.number]).columns.tolist()
                    cats = [c for c in feature_cols if c in nc][:6]
                    pv = [float(user_inputs[c]) for c in cats]
                    pop = [float(df[c].mean()) for c in cats]
                    mx = [float(df[c].max()) for c in cats]
                    np_ = [round(p/m,3) if m!=0 else 0 for p,m in zip(pv,mx)]
                    npo = [round(p/m,3) if m!=0 else 0 for p,m in zip(pop,mx)]
                    fig_r = go.Figure()
                    fig_r.add_trace(go.Scatterpolar(r=np_+[np_[0]],theta=cats+[cats[0]],fill='toself',name='Patient',fillcolor='rgba(255,99,132,0.3)',line=dict(color='rgb(255,99,132)',width=2)))
                    fig_r.add_trace(go.Scatterpolar(r=npo+[npo[0]],theta=cats+[cats[0]],fill='toself',name='Population',fillcolor='rgba(54,162,235,0.3)',line=dict(color='rgb(54,162,235)',width=2)))
                    fig_r.update_layout(polar=dict(radialaxis=dict(visible=True,range=[0,max(max(np_),max(npo))*1.15])),template=pt,height=300,margin=dict(l=40,r=40,t=20,b=20),showlegend=True)
                    st.plotly_chart(fig_r, use_container_width=True)
                except Exception:
                    st.warning("Radar unavailable.")

            try:
                session = Session()
                rf_p = results['ml_predictions'].get('RF', {})
                rec = PatientRecord(age=user_inputs.get('age'),sex=user_inputs.get('sex'),cp=user_inputs.get('cp'),trestbps=user_inputs.get('trestbps'),chol=user_inputs.get('chol'),fbs=user_inputs.get('fbs'),restecg=user_inputs.get('restecg'),thalach=user_inputs.get('thalach'),exang=user_inputs.get('exang'),oldpeak=user_inputs.get('oldpeak'),slope=user_inputs.get('slope'),ca=user_inputs.get('ca'),thal=user_inputs.get('thal'),prediction_rf=rf_p.get('label','N/A'),fuzzy_risk_score=results['fuzzy_score'],ahp_decision=results['decision'])
                session.add(rec)
                session.commit()
                session.close()
            except Exception:
                pass

    # ===================== CLINICAL CONSULTATION =====================
    elif page == "🏥 Clinical Consultation":
        st.title("🏥 Clinical Consultation Room")
        st.markdown("Select agents, fill the patient profile, and get a personalized multi-agent assessment.")
        
        st.markdown("### Select Consulting Agents")
        ac1, ac2, ac3, ac4 = st.columns(4)
        with ac1:
            nurse_on = st.checkbox("👩‍⚕️ NurseAgent", value=True)
            st.markdown("<div style='padding:10px;border-radius:10px;border:1.5px solid #636efa33;background:#636efa0a;text-align:center;'><b>Triage</b><br><small>Anomaly Detection</small></div>", unsafe_allow_html=True)
        with ac2:
            doctor_on = st.checkbox("👨‍⚕️ DoctorAgent", value=True)
            st.markdown("<div style='padding:10px;border-radius:10px;border:1.5px solid #ef553b33;background:#ef553b0a;text-align:center;'><b>Diagnosis</b><br><small>ML Ensemble</small></div>", unsafe_allow_html=True)
        with ac3:
            ai_on = st.checkbox("🤖 AIToolAgent", value=True)
            st.markdown("<div style='padding:10px;border-radius:10px;border:1.5px solid #00cc9633;background:#00cc960a;text-align:center;'><b>Uncertainty</b><br><small>POMDP Model</small></div>", unsafe_allow_html=True)
        with ac4:
            admin_on = st.checkbox("🏥 AdminAgent", value=True)
            st.markdown("<div style='padding:10px;border-radius:10px;border:1.5px solid #ab63fa33;background:#ab63fa0a;text-align:center;'><b>AHP Decision</b><br><small>Multi-Criteria</small></div>", unsafe_allow_html=True)
        
        st.markdown("---")
        st.markdown("### 📋 Patient Intake Form")
        with st.form("consultation_form"):
            p1, p2 = st.columns(2)
            patient_name = p1.text_input("Patient Full Name", placeholder="e.g. John Doe")
            patient_age = p2.number_input("Age", min_value=1, max_value=120, value=45)
            p3, p4 = st.columns(2)
            patient_sex = p3.selectbox("Sex", ["Male", "Female"])
            patient_bp = p4.number_input("Resting Blood Pressure (mmHg)", min_value=60, max_value=250, value=130)
            p5, p6 = st.columns(2)
            patient_chol = p5.number_input("Cholesterol (mg/dl)", min_value=50, max_value=600, value=220)
            patient_hr = p6.number_input("Max Heart Rate Achieved", min_value=50, max_value=250, value=150)
            p7, p8 = st.columns(2)
            patient_oldpeak = p7.number_input("ST Depression (oldpeak)", min_value=0.0, max_value=7.0, value=1.0, step=0.1)
            patient_fbs = p8.selectbox("Fasting Blood Sugar > 120?", ["No", "Yes"])
            p9, p10 = st.columns(2)
            patient_cp = p9.selectbox("Chest Pain Type", ["0 - Typical Angina", "1 - Atypical Angina", "2 - Non-anginal", "3 - Asymptomatic"])
            patient_exang = p10.selectbox("Exercise-Induced Angina?", ["No", "Yes"])
            medical_history = st.text_area("📝 Medical History", placeholder="e.g. Diabetes type 2, family history of heart disease...", height=100)
            current_symptoms = st.text_area("🩺 Current Symptoms", placeholder="e.g. Chest pain, shortness of breath, fatigue...", height=100)
            consult_submit = st.form_submit_button("🩺 Begin Consultation", use_container_width=True)

        if consult_submit:
            if not patient_name.strip():
                st.error("Please enter the patient's name.")
            else:
                pd_ = {'age': patient_age, 'sex': 1 if patient_sex == 'Male' else 0, 'cp': int(patient_cp[0]),
                       'trestbps': patient_bp, 'chol': patient_chol, 'fbs': 1 if patient_fbs == 'Yes' else 0,
                       'restecg': 0, 'thalach': patient_hr, 'exang': 1 if patient_exang == 'Yes' else 0,
                       'oldpeak': patient_oldpeak, 'slope': 1, 'ca': 0, 'thal': 2}
                idf = pd.DataFrame([pd_])
                for col in idf.columns: idf[col] = pd.to_numeric(idf[col], errors='coerce')
                
                st.markdown("---")
                st.markdown(f"### 🩺 Consultation Report for **{patient_name}**")
                
                # NLP symptoms
                sf = []
                st_text = (medical_history + " " + current_symptoms).lower()
                kw = {'chest pain': '🔴 Chest pain — cardiac evaluation critical', 'shortness of breath': '🔴 Dyspnea — cardiac/pulmonary involvement',
                      'dizziness': '⚠️ Dizziness — orthostatic hypotension', 'diabetes': '⚠️ Diabetic history — elevated CV risk',
                      'family history': '⚠️ Family history — genetic predisposition', 'smoking': '🔴 Smoking — major risk factor',
                      'hypertension': '⚠️ Hypertension — monitor closely', 'fatigue': '⚠️ Fatigue — cardiac output issues',
                      'palpitation': '🔴 Palpitations — arrhythmia screening', 'swelling': '⚠️ Edema — fluid retention',
                      'stent': '🔴 Prior stent — cardiac intervention history', 'obesity': '⚠️ Obesity — metabolic syndrome'}
                for k, f in kw.items():
                    if k in st_text: sf.append(f)
                if sf:
                    st.markdown("#### 🔍 Symptom Analysis")
                    for f in sf: st.markdown(f"- {f}")
                
                triage = nurse_agent.triage_patient(pd_) if nurse_on else {'triage_level':'ROUTINE','severity_score':0,'anomalies':[],'reasoning':'Not consulted.'}
                ml_preds = doctor_agent.predict(idf) if doctor_on else {}
                
                if nurse_on:
                    tc = {'URGENT':'#ff4b4b','PRIORITY':'#ffa100','ROUTINE':'#21c354'}.get(triage['triage_level'],'#888')
                    st.markdown(f"""<div class="consult-report" style="border-left-color:{tc};"><h4>👩‍⚕️ NurseAgent — Triage</h4>
                    <p><b>Level:</b> <span style="color:{tc};font-weight:bold;font-size:1.2em;">{triage['triage_level']}</span> | Severity: {triage['severity_score']}</p></div>""", unsafe_allow_html=True)
                    if triage['anomalies']:
                        with st.expander("View Anomalies", expanded=True):
                            for a in triage['anomalies']: st.markdown(f"- {a}")
                
                if doctor_on and ml_preds:
                    rf = ml_preds.get('RF', {})
                    rc = '#ff4b4b' if rf.get('label') == 'High Risk' else '#21c354'
                    st.markdown(f"""<div class="consult-report" style="border-left-color:{rc};"><h4>👨‍⚕️ DoctorAgent — ML Diagnosis</h4>
                    <p><b>RF:</b> <span style="color:{rc};font-weight:bold;font-size:1.2em;">{rf.get('label','N/A')}</span> ({rf.get('confidence',0):.1%})</p></div>""", unsafe_allow_html=True)
                    mc = st.columns(3)
                    for idx, (mk, mv) in enumerate(ml_preds.items()):
                        c = '#ff4b4b' if mv['label'] == 'High Risk' else '#21c354'
                        mc[idx].markdown(f"<div style='text-align:center;padding:10px;border-radius:8px;border:1px solid {c}33;'><small>{doctor_agent.MODEL_FULL_NAMES.get(mk,mk)}</small><br><b style='color:{c};'>{mv['label']}</b><br><small>{mv['confidence']:.1%}</small></div>", unsafe_allow_html=True)
                
                if ai_on:
                    ai_local = AIToolAgent()
                    belief = ai_local.update_belief(pd_, triage, ml_preds)
                    uncertainty = ai_local.get_uncertainty()
                    dom, prob = ai_local.get_dominant_state()
                    dc = '#21c354' if dom == 'Healthy' else '#ffa100' if dom == 'At-Risk' else '#ff4b4b'
                    st.markdown(f"""<div class="consult-report" style="border-left-color:{dc};"><h4>🤖 AIToolAgent — POMDP</h4>
                    <p><b>Dominant:</b> <span style="color:{dc};font-weight:bold;font-size:1.2em;">{dom}</span> (P={prob:.1%}) | Uncertainty: {uncertainty:.0%}</p></div>""", unsafe_allow_html=True)
                    fig_b = go.Figure(data=[go.Bar(x=list(belief.keys()),y=list(belief.values()),text=[f"{v:.1%}" for v in belief.values()],textposition='auto',marker_color=['#21c354','#ffa100','#ff4b4b'])])
                    fig_b.update_layout(yaxis_range=[0,1],template=pt,height=280,margin=dict(l=20,r=20,t=10,b=20))
                    st.plotly_chart(fig_b, use_container_width=True)
                else:
                    belief = {'Healthy':0.33,'At-Risk':0.34,'Critical':0.33}; uncertainty = 0.5
                
                if admin_on:
                    decision, score, criteria, fuzzy = admin_agent.make_decision(ml_preds, triage, belief, uncertainty, pd_)
                    dec_c = '#ff4b4b' if 'High' in decision else '#ffa100' if 'Medium' in decision else '#21c354'
                    st.markdown(f"""<div class="consult-report" style="border-left-color:{dec_c};"><h4>🏥 AdminAgent — AHP Decision</h4>
                    <p style="font-size:1.3em;"><b style="color:{dec_c};">{decision}</b></p>
                    <p>AHP Score: {score:.2%} | Fuzzy Risk: {fuzzy:.2%}</p></div>""", unsafe_allow_html=True)
                    fig_c = go.Figure(data=[go.Bar(x=list(criteria.keys()),y=list(criteria.values()),text=[f"{v:.2f}" for v in criteria.values()],textposition='auto',marker_color=['#636efa','#ffa15a','#00cc96','#ab63fa'])])
                    fig_c.update_layout(yaxis_range=[0,1],template=pt,height=280,margin=dict(l=20,r=20,t=10,b=20))
                    st.plotly_chart(fig_c, use_container_width=True)
                else:
                    decision = "N/A"; score = 0; criteria = {}; fuzzy = 0
                
                st.markdown("---")
                st.markdown("### 📝 Clinical Summary")
                agents_used = []
                if nurse_on: agents_used.append("NurseAgent")
                if doctor_on: agents_used.append("DoctorAgent")
                if ai_on: agents_used.append("AIToolAgent")
                if admin_on: agents_used.append("AdministratorAgent")
                st.info(f"**Patient:** {patient_name} | **Age:** {patient_age} | **Sex:** {patient_sex}\n\n**Agents:** {', '.join(agents_used)}\n\n**Decision:** {decision} (Score: {score:.2%})\n\n**Recommendation:** Forward to attending physician for clinical validation.")
                
                # PDF Export
                if PDF_AVAILABLE and admin_on:
                    st.markdown("### 📄 Export Clinical Report")
                    pdf_bytes = generate_pdf_report(patient_name, patient_age, patient_sex, medical_history, current_symptoms, sf, triage, ml_preds, belief, uncertainty, decision, score, criteria, fuzzy)
                    st.download_button("📄 Download PDF Report", data=bytes(pdf_bytes), file_name=f"PulseAI_Report_{patient_name.replace(' ','_')}.pdf", mime="application/pdf", use_container_width=True)

    # ===================== COMPARATIVE ANALYSIS =====================
    elif page == "🏆 Comparative Analysis":
        st.title("🏆 Comparative Case Analysis")
        st.markdown("Run **all 4 case studies** simultaneously and compare how the multi-agent system responds.")
        
        feature_cols = [c for c in df.columns if c.lower() != 'target']
        comparison = []
        raw_scores = []  # Store raw float scores for charts
        
        for case_name, case_data in CASE_STUDIES.items():
            idf = pd.DataFrame([case_data])
            for col in idf.columns: idf[col] = pd.to_numeric(idf[col], errors='coerce')
            r = run_collaboration(case_data, nurse_agent, doctor_agent, AIToolAgent(), admin_agent, idf)
            dom = max(r['belief_state'], key=r['belief_state'].get)
            rf_label = r['ml_predictions'].get('RF', {}).get('label', 'N/A')
            raw_scores.append(float(r['final_score']))
            comparison.append({
                'Case': case_name,
                'Age': case_data.get('age'),
                'Triage': r['triage']['triage_level'],
                'ML (RF)': rf_label,
                'POMDP State': dom,
                'Uncertainty': f"{r['uncertainty']:.0%}",
                'Fuzzy Risk': f"{r['fuzzy_score']:.2%}",
                'AHP Score': f"{r['final_score']:.2%}",
                'Final Decision': r['decision']
            })
        
        df_comp = pd.DataFrame(comparison)
        st.dataframe(df_comp, use_container_width=True, hide_index=True)
        
        st.markdown("---")
        # Visual comparison charts
        c1, c2 = st.columns(2)
        with c1:
            fig_comp = go.Figure(data=[go.Bar(
                x=[c['Case'] for c in comparison], y=raw_scores,
                text=[f"{s:.2%}" for s in raw_scores], textposition='auto',
                marker_color=['#21c354', '#ffa100', '#ff4b4b', '#636efa']
            )])
            fig_comp.update_layout(title="AHP Score Comparison", template=pt, yaxis_range=[0,1])
            st.plotly_chart(fig_comp, use_container_width=True)
        
        with c2:
            triage_map = {'ROUTINE': 1, 'PRIORITY': 2, 'URGENT': 3}
            triage_vals = [triage_map.get(c['Triage'], 0) for c in comparison]
            fig_tri = go.Figure(data=[go.Bar(
                x=[c['Case'] for c in comparison], y=triage_vals,
                text=[c['Triage'] for c in comparison], textposition='auto',
                marker_color=['#21c354' if t==1 else '#ffa100' if t==2 else '#ff4b4b' for t in triage_vals]
            )])
            fig_tri.update_layout(title="Triage Level Comparison", template=pt, yaxis=dict(tickvals=[1,2,3], ticktext=['ROUTINE','PRIORITY','URGENT']))
            st.plotly_chart(fig_tri, use_container_width=True)
        
        # POMDP comparison
        st.markdown("### POMDP Belief States Across Cases")
        pomdp_data = []
        for case_name, case_data in CASE_STUDIES.items():
            idf = pd.DataFrame([case_data])
            for col in idf.columns: idf[col] = pd.to_numeric(idf[col], errors='coerce')
            ai = AIToolAgent()
            nurse_t = nurse_agent.triage_patient(case_data)
            ml_p = doctor_agent.predict(idf)
            b = ai.update_belief(case_data, nurse_t, ml_p)
            for state, prob in b.items():
                pomdp_data.append({'Case': case_name, 'State': state, 'Probability': prob})
        
        df_pomdp = pd.DataFrame(pomdp_data)
        fig_pomdp = px.bar(df_pomdp, x='Case', y='Probability', color='State', barmode='group',
                           color_discrete_map={'Healthy':'#21c354','At-Risk':'#ffa100','Critical':'#ff4b4b'}, template=pt)
        fig_pomdp.update_layout(title="POMDP Belief Distribution Comparison", yaxis_range=[0,1])
        st.plotly_chart(fig_pomdp, use_container_width=True)

    # ===================== SYSTEM ARCHITECTURE =====================
    elif page == "📖 System Architecture":
        st.title("📖 System Architecture & Theory")
        st.markdown("Complete technical documentation of the Pulse.AI multi-agent framework.")
        
        st.markdown("---")
        st.markdown("### 🔄 Agent Communication Flow")
        st.markdown("""
        ```
        ┌─────────────┐     ┌──────────────┐     ┌──────────────┐     ┌────────────────┐
        │  Patient     │────▶│ NurseAgent   │────▶│  AIToolAgent │────▶│ AdminAgent     │
        │  Data Input  │     │ (Triage)     │     │  (POMDP)     │     │ (AHP Decision) │
        └─────────────┘     └──────────────┘     └──────────────┘     └────────────────┘
              │                                         ▲                      ▲
              │              ┌──────────────┐           │                      │
              └─────────────▶│ DoctorAgent  │───────────┘──────────────────────┘
                             │ (ML Models)  │
                             └──────────────┘
        ```
        """)
        
        st.markdown("---")
        st.markdown("### 🤖 POMDP — Partially Observable Markov Decision Process")
        st.markdown("""
        The AIToolAgent implements a POMDP to model **uncertainty in patient data**.
        
        **States** (Hidden): `S = {Healthy, At-Risk, Critical}`
        
        **Transition Matrix** `T(s'|s)` — How health states evolve:
        """)
        T = AIToolAgent.TRANSITION_MATRIX
        st.dataframe(pd.DataFrame(T, index=['Healthy','At-Risk','Critical'], columns=['→ Healthy','→ At-Risk','→ Critical']), use_container_width=True)
        
        st.markdown("""
        **Observation Matrix** `O(o|s)` — How noisy tests map to true states:
        """)
        O = AIToolAgent.OBSERVATION_MATRIX
        st.dataframe(pd.DataFrame(O, index=['Healthy','At-Risk','Critical'], columns=['Normal Test','Borderline','Abnormal']), use_container_width=True)
        
        st.markdown(r"""
        **Bayesian Belief Update:**
        
        1. **Prediction Step:** $b'(s') = \sum_{s} T(s'|s) \cdot b(s)$
        2. **Update Step:** $b(s') = \eta \cdot O(o|s') \cdot b'(s')$
        
        Where $\eta$ is a normalization constant and $b(s)$ is the belief distribution.
        
        **Uncertainty** is measured via Shannon Entropy: $H = -\sum_s b(s) \log_2 b(s)$
        """)
        
        # POMDP Convergence Simulation
        st.markdown("---")
        st.markdown("### 📉 POMDP Convergence Simulation")
        st.markdown("Watch how the belief state converges over repeated observations (Monte Carlo).")
        
        n_steps = st.slider("Number of Observation Steps", min_value=5, max_value=30, value=15)
        sim_scenario = st.selectbox("Simulation Scenario", list(CASE_STUDIES.keys()))
        
        if st.button("▶️ Run Simulation"):
            case = CASE_STUDIES[sim_scenario]
            idf = pd.DataFrame([case])
            for col in idf.columns: idf[col] = pd.to_numeric(idf[col], errors='coerce')
            
            ai_sim = AIToolAgent()
            nurse_t = nurse_agent.triage_patient(case)
            ml_p = doctor_agent.predict(idf)
            
            steps_x = [0]
            healthy_y = [round(1/3, 4)]
            atrisk_y = [round(1/3, 4)]
            critical_y = [round(1/3, 4)]
            for step in range(1, n_steps + 1):
                b = ai_sim.update_belief(case, nurse_t, ml_p)
                steps_x.append(step)
                healthy_y.append(round(float(b['Healthy']), 4))
                atrisk_y.append(round(float(b['At-Risk']), 4))
                critical_y.append(round(float(b['Critical']), 4))
            
            fig_conv = go.Figure()
            fig_conv.add_trace(go.Scatter(x=steps_x, y=healthy_y, mode='lines+markers', name='Healthy', line=dict(color='#21c354', width=3), marker=dict(size=6)))
            fig_conv.add_trace(go.Scatter(x=steps_x, y=atrisk_y, mode='lines+markers', name='At-Risk', line=dict(color='#ffa100', width=3), marker=dict(size=6)))
            fig_conv.add_trace(go.Scatter(x=steps_x, y=critical_y, mode='lines+markers', name='Critical', line=dict(color='#ff4b4b', width=3), marker=dict(size=6)))
            fig_conv.update_layout(title=f"POMDP Belief Convergence - {sim_scenario}", xaxis_title="Observation Step", yaxis_title="Belief Probability", yaxis_range=[0,1], template=pt, height=450)
            st.plotly_chart(fig_conv, use_container_width=True)
            
            st.success(f"**Converged after {n_steps} steps:** Healthy={healthy_y[-1]:.1%}, At-Risk={atrisk_y[-1]:.1%}, Critical={critical_y[-1]:.1%}")
        
        st.markdown("---")
        st.markdown("### ⚖️ AHP — Analytic Hierarchy Process")
        st.markdown("""
        The AdministratorAgent uses AHP to balance **4 decision criteria**:
        
        | Criteria | Description |
        |----------|-------------|
        | **Accuracy** | ML model confidence from DoctorAgent |
        | **Cost** | Estimated cost of intervention (lower = better) |
        | **Patient Satisfaction** | Inversely proportional to diagnostic uncertainty |
        | **Resource Allocation** | Hospital resource efficiency based on triage |
        
        **Pairwise Comparison Matrix** (Expert-derived):
        """)
        P = AdministratorAgent.PAIRWISE_MATRIX
        st.dataframe(pd.DataFrame(P, index=AdministratorAgent.CRITERIA, columns=AdministratorAgent.CRITERIA).round(3), use_container_width=True)
        
        st.markdown("**Derived Priority Weights:**")
        ahp_w = admin_agent.get_ahp_weights_dict()
        fig_w = go.Figure(data=[go.Bar(x=list(ahp_w.keys()), y=list(ahp_w.values()),
            text=[f"{v:.2%}" for v in ahp_w.values()], textposition='auto',
            marker_color=['#636efa', '#ffa15a', '#00cc96', '#ab63fa'])])
        fig_w.update_layout(template=pt, yaxis_title="Weight", height=350)
        st.plotly_chart(fig_w, use_container_width=True)
        
        st.markdown(r"""
        **Final Decision Formula:**
        
        $\text{AHP Score} = \sum_{i} w_i \cdot s_i$
        
        $\text{Combined} = 0.6 \times \text{AHP Score} + 0.4 \times (1 - \text{Fuzzy Risk})$
        
        Where $w_i$ are the AHP weights and $s_i$ are the criterion-level scores.
        """)

    # ===================== PATIENT HISTORY =====================
    elif page == "🗂️ Patient History":
        st.title("🗂️ Pulse.AI Patient Registry")
        try:
            session = Session()
            records = session.query(PatientRecord).all()
            session.close()
            if records:
                hd = [{"ID": r.id, "Age": r.age, "Chol": r.chol, "HR": r.thalach,
                       "RF Pred": r.prediction_rf, "Fuzzy": f"{r.fuzzy_risk_score:.2%}" if r.fuzzy_risk_score else "N/A",
                       "Decision": r.ahp_decision, "Date": r.created_at.strftime("%Y-%m-%d %H:%M") if r.created_at else "N/A"} for r in records]
                st.dataframe(pd.DataFrame(hd), use_container_width=True)
                fig_h = px.pie(pd.DataFrame(hd), names='Decision', title='Decision Distribution', hole=0.3, template=pt)
                st.plotly_chart(fig_h)
            else:
                st.info("No records yet.")
        except Exception:
            st.error("Database error.")

else:
    st.markdown("""
    # 🧬 Welcome to Pulse.AI
    ### Multi-Agent Healthcare Decision Support System
    
    | Agent | Role | Technology |
    |-------|------|------------|
    | 👩‍⚕️ **NurseAgent** | Triage & Anomaly Detection | Rule-based Clinical Scoring |
    | 👨‍⚕️ **DoctorAgent** | ML-Based Diagnosis | Random Forest, Logistic Regression, Decision Tree |
    | 🤖 **AIToolAgent** | Uncertainty Quantification | POMDP (Partially Observable MDP) |
    | 🏥 **AdminAgent** | Resource Optimization | Fuzzy Logic + AHP (Analytic Hierarchy Process) |
    
    **Upload `heart.csv` or any clinical dataset to begin.**
    """)
