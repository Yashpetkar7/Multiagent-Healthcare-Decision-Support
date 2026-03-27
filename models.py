import datetime
from sqlalchemy import Column, Integer, Float, String, DateTime
from sqlalchemy.orm import declarative_base

Base = declarative_base()

class PatientRecord(Base):
    __tablename__ = "patient_records"

    id = Column(Integer, primary_key=True, index=True)
    age = Column(Float, nullable=True)
    sex = Column(Float, nullable=True)
    cp = Column(Float, nullable=True)
    trestbps = Column(Float, nullable=True)
    chol = Column(Float, nullable=True)
    fbs = Column(Float, nullable=True)
    restecg = Column(Float, nullable=True)
    thalach = Column(Float, nullable=True)
    exang = Column(Float, nullable=True)
    oldpeak = Column(Float, nullable=True)
    slope = Column(Float, nullable=True)
    ca = Column(Float, nullable=True)
    thal = Column(Float, nullable=True)
    
    # ML Outputs
    prediction_lr = Column(String, nullable=True)
    prediction_rf = Column(String, nullable=True)
    prediction_dt = Column(String, nullable=True)
    
    # Advanced Agents
    fuzzy_risk_score = Column(Float, nullable=True)
    ahp_decision = Column(String, nullable=True)
    
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
