import os
from fpdf import FPDF
from datetime import datetime

class PDFReport(FPDF):
    def header(self):
        self.set_font('Helvetica', 'B', 24)
        self.set_text_color(33, 37, 41)
        self.cell(0, 15, 'Pulse.AI System Architecture & Presentation Report', 0, 1, 'C')
        self.set_font('Helvetica', 'I', 12)
        self.set_text_color(100, 100, 100)
        self.cell(0, 10, 'Multi-Agent Healthcare Decision Support System', 0, 1, 'C')
        self.line(10, 35, 200, 35)
        self.ln(10)

    def footer(self):
        self.set_y(-15)
        self.set_font('Helvetica', 'I', 8)
        self.set_text_color(128)
        self.cell(0, 10, f'Page {self.page_no()}', 0, 0, 'C')

    def chapter_title(self, title):
        self.set_font('Helvetica', 'B', 16)
        self.set_text_color(0, 51, 153)
        self.cell(0, 10, title, 0, 1, 'L')
        self.ln(2)

    def chapter_body(self, text):
        self.set_font('Helvetica', '', 11)
        self.set_text_color(0, 0, 0)
        # Handle some basic unicode normalization just in case
        text = text.replace('\u2014', '-').replace('\u2013', '-').replace('\u2018', "'").replace('\u2019', "'").replace('\u201c', '"').replace('\u201d', '"')
        text = text.encode('latin-1', 'replace').decode('latin-1')
        self.multi_cell(0, 6, text)
        self.ln(5)
        
    def add_image_safe(self, img_path, w=170):
        if os.path.exists(img_path):
            self.image(img_path, x='C', w=w)
            self.ln(5)
        else:
            self.set_font('Helvetica', 'I', 10)
            self.set_text_color(255, 0, 0)
            self.cell(0, 10, f'[Image not found: {os.path.basename(img_path)}]', 0, 1, 'C')
            self.ln(5)

# Initialize PDF
pdf = PDFReport()
pdf.add_page()
pdf.set_auto_page_break(auto=True, margin=15)

# --- 1. Executive Summary ---
pdf.chapter_title('1. Executive Summary')
pdf.chapter_body(
    "Pulse.AI is a state-of-the-art Multi-Agent Healthcare Decision Support System (DSS). "
    "Unlike traditional single-model AI applications, Pulse.AI uses a collaborative 'mixture of experts' "
    "approach. It breaks down the complex task of patient diagnosis into four distinct roles, mimicking "
    "a real-world hospital environment. By combining Machine Learning, Natural Language Processing (NLP), "
    "Fuzzy Logic, and advanced math models like POMDP and AHP, the system ensures accurate, explainable, and robust clinical decisions."
)

# --- 2. The Four Specialized Agents ---
pdf.chapter_title('2. The Collaborative Multi-Agent Architecture')
pdf.chapter_body(
    "The core innovation of Pulse.AI lies in its four specialized agents working in sequence to evaluate a patient:\n\n"
    "👩‍⚕️ NurseAgent (Triage & NLP Anomaly Detection)\n"
    "The first point of contact. It reads the patient's medical history and current symptoms using Natural Language Processing (NLP) "
    "to detect high-risk keywords (e.g., 'chest pain', 'shortness of breath'). It applies clinical rule-based scoring to assign a Triage Level (ROUTINE, PRIORITY, URGENT).\n\n"
    
    "👨‍⚕️ DoctorAgent (Machine Learning Diagnosis)\n"
    "The specialist. It uses an ensemble of three Machine Learning models: Random Forest, Logistic Regression, and Decision Tree. "
    "These models analyze the patient's vitals (age, blood pressure, cholesterol, max heart rate, etc.) and predict the probability of cardiovascular disease.\n\n"
    
    "🤖 AIToolAgent (POMDP Uncertainty Quantification)\n"
    "The mathematician. Medical tests are rarely 100% accurate. This agent uses a Partially Observable Markov Decision Process (POMDP) "
    "to calculate the 'Belief State' (Healthy, At-Risk, Critical) based on noisy observations. It outputs a mathematical Uncertainty Index using Shannon Entropy.\n\n"
    
    "🏥 AdministratorAgent (AHP Multi-Criteria Decision)\n"
    "The hospital director. It uses the Analytic Hierarchy Process (AHP) to weigh four competing criteria: Diagnostic Accuracy, Intervention Cost, "
    "Patient Satisfaction, and Resource Allocation. It combines the ML predictions, Triage severity, and POMDP belief to render the "
    "FINAL clinical decision and output a final risk score."
)

# Add Agent Flow Image (assuming it exists in the artifacts dir)
artifact_dir = r"C:\Users\yashp\.gemini\antigravity\brain\b0197bdc-3c84-4192-bbca-9efb57d3cb7a"
sankey_img = os.path.join(artifact_dir, "dashboard_sankey_1774599924929.png")
pdf.add_image_safe(sankey_img, w=180)

# --- 3. Key Mathematical Frameworks ---
pdf.add_page()
pdf.chapter_title('3. Advanced Mathematical Frameworks Used')
pdf.chapter_body(
    "To ensure hospital-grade reliability, Pulse.AI relies on rigorous mathematical frameworks:\n\n"
    "1. Partially Observable Markov Decision Process (POMDP)\n"
    "Used by the AIToolAgent. In medicine, a patient's true health state is hidden. "
    "The POMDP uses a Transition Matrix (how diseases progress over time) and an Observation Matrix (the accuracy of medical tests). "
    "Using Bayesian Inference, it continuously updates the probability that a patient is Healthy, At-Risk, or Critical as new test results arrive.\n\n"
    
    "2. Analytic Hierarchy Process (AHP)\n"
    "Used by the AdministratorAgent. AHP is a structured technique for organizing and analyzing complex decisions. "
    "We defined a Pairwise Comparison Matrix to determine the relative importance of Accuracy vs. Cost vs. Satisfaction vs. Resources. "
    "This prevents the system from recommending unnecessary, expensive treatments if the certainty is low and the triage is routine.\n\n"
    
    "3. Fuzzy Logic Risk Scoring\n"
    "Medical data isn't just binary 'safe' or 'dangerous'. A blood pressure of 139 is technically normal, and 141 is high, but clinically they are almost identical. "
    "We use Scikit-Fuzzy to map vital signs to continuous membership functions, generating a smooth, nuanced Fuzzy Risk Score."
)

# --- 4. System Features Overview ---
pdf.chapter_title('4. UI & Dashboard Features')
pdf.chapter_body(
    "The Streamlit-based web application provides an immersive, interactive environment:\n\n"
    "🔹 Clinical Consultation Room: A doctor-facing interface to input patient vitals, history, and symptoms, and generate a downloadable PDF report.\n"
    "🔹 Multi-Agent Collaboration Terminal: A live chat-log interface where you can watch the Nurse, Doctor, AI Tool, and Admin agents communicate and reason through a case.\n"
    "🔹 Model Deep-Dive: A data science view providing Confusion Matrices, ROC Curves, and Precision-Recall charts to prove the ML models are accurate and not just guessing.\n"
    "🔹 Comparative Analysis: A benchmarking tool to run up to 4 different patient profiles simultaneously to see how the system reacts differently to an athlete versus a high-risk emergency patient."
)

# Add Verdict Image
verdict_img = os.path.join(artifact_dir, "collaboration_results_charts_1774598460525.png")
pdf.add_image_safe(verdict_img, w=180)

# --- 5. Conclusion ---
pdf.chapter_title('5. Conclusion & Real-World Impact')
pdf.chapter_body(
    "Pulse.AI represents the future of AI in healthcare. It solves the 'Black Box' problem of traditional AI. "
    "Instead of a single server spitting out a random prediction, Pulse.AI provides an auditable, collaborative chain of reasoning. "
    "If the AdministratorAgent recommends a 'Priority Follow-up', the doctor can look back and see exactly what the NurseAgent flagged, "
    "what probability the DoctorAgent assigned, and what mathematical uncertainty the AIToolAgent calculated. "
    "This builds trust, safety, and reliability."
)

output_path = r"c:\Users\yashp\OneDrive\Desktop\final_healthcare_system\PulseAI_Presentation_Report.pdf"
pdf.output(output_path)
print(f"Presentation report successfully generated at: {output_path}")
