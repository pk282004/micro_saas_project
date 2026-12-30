import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from src.agent import audit_agent

app = FastAPI(title="Bill Leak Detector API")
model = joblib.load("models/model.joblib")

class BillInput(BaseModel):
    vendor: str
    expected_amount: float
    billed_amount: float
    active_seats: int
    days_since_last_login: int

@app.get("/")
def health_check():
    return {"status": "ok", "message": "Bill Leak Detector API is running"}

@app.post("/audit-bill")
def audit_bill(bill: BillInput):
    try:
        pct_change = (bill.billed_amount - bill.expected_amount) / bill.expected_amount

        input_df = pd.DataFrame(
            [
                {
                    "vendor": bill.vendor,
                    "expected_amount": bill.expected_amount,
                    "billed_amount": bill.billed_amount,
                    "pct_change": pct_change,
                    "active_seats": bill.active_seats,
                    "days_since_last_login": bill.days_since_last_login,
                }
            ]
        )

        prediction = int(model.predict(input_df)[0])
        leak_probability = float(model.predict_proba(input_df)[0][1])

        retrieved_policy = None
        dispute_email = None

        if prediction == 1:
            agent_result = audit_agent.invoke(
                {
                    "vendor": bill.vendor,
                    "expected_amount": bill.expected_amount,
                    "billed_amount": bill.billed_amount,
                    "days_inactive": bill.days_since_last_login,
                    "retrieved_policy": "",
                    "dispute_email": "",
                }
            )
            retrieved_policy = agent_result["retrieved_policy"]
            dispute_email = agent_result["dispute_email"]

        return {
            "vendor": bill.vendor,
            "is_overcharge": bool(prediction),
            "leak_probability": round(leak_probability * 100, 2),
            "retrieved_policy": retrieved_policy,
            "dispute_email": dispute_email,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {str(e)}")
