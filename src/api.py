import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from src.agent import audit_agent

app = FastAPI(title="Procurement Invoice Fraud & Leak Detector API")
model = joblib.load("models/model.joblib")

class InvoiceInput(BaseModel):
    invoice_amount: float
    currency: str = "USD"
    payment_terms: str = "Net 30"
    invoice_type: str = "Standard"
    submission_hour: int = 14
    supplier_invoice_count_30d: float = 5.0
    supplier_avg_amount_90d: float = 1200.0
    invoice_amount_zscore: float = 0.5
    duplicate_invoice_flag: int = 0
    split_invoice_flag: int = 0
    late_night_submission_flag: int = 0
    supplier_country: str = "US"
    supplier_age_days: int = 365
    supplier_risk_score: float = 0.2
    blacklisted_flag: int = 0
    avg_invoice_amount: float = 1200.0

@app.get("/")
def health_check():
    return {"status": "ok", "message": "Procurement Invoice Fraud Detector API is running"}

@app.post("/audit-bill")
def audit_bill(invoice: InvoiceInput):
    try:
        input_df = pd.DataFrame([invoice.model_dump()])
        prediction = int(model.predict(input_df)[0])
        leak_probability = float(model.predict_proba(input_df)[0][1])

        retrieved_policy = None
        dispute_email = None

        if prediction == 1:
            agent_result = audit_agent.invoke(
                {
                    "invoice_amount": invoice.invoice_amount,
                    "supplier_avg_amount_90d": invoice.supplier_avg_amount_90d,
                    "invoice_amount_zscore": invoice.invoice_amount_zscore,
                    "duplicate_invoice_flag": invoice.duplicate_invoice_flag,
                    "split_invoice_flag": invoice.split_invoice_flag,
                    "blacklisted_flag": invoice.blacklisted_flag,
                    "supplier_risk_score": invoice.supplier_risk_score,
                    "retrieved_policy": "",
                    "dispute_email": "",
                }
            )
            retrieved_policy = agent_result["retrieved_policy"]
            dispute_email = agent_result["dispute_email"]

        return {
            "is_overcharge": bool(prediction),
            "leak_probability": round(leak_probability * 100, 2),
            "retrieved_policy": retrieved_policy,
            "dispute_email": dispute_email,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {str(e)}")
