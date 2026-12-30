import requests
import streamlit as st

st.set_page_config(page_title="Procurement Invoice Fraud & Leak Detector", page_icon="🧾", layout="wide")

st.title("🧾 Procurement Invoice Fraud & Leak Detector")
st.caption("ML Watchdog (XGBoost — 0.953 F1) + Compliance RAG Agent (LangGraph & Groq)")

# Sidebar: Backend API URL (switch easily between localhost and your live Render URL)
with st.sidebar:
    st.header("⚙️ Connection Settings")
    base_url = st.text_input(
        "Render Base URL",
        value="https://micro-saas-project.onrender.com/",
        help="Your live Render service URL.",
    )
    api_url = f"{base_url.rstrip('/')}/audit-bill"




    st.info(
        "**Model Metrics (60k Holdout Test):**\n"
        "- **F1-Score:** `0.9531`\n"
        "- **ROC-AUC:** `0.9630`\n"
        "- **Fraud Precision:** `98%`"
    )

with st.form("invoice_audit_form"):
    st.subheader("1. Invoice & Payment Details")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        invoice_amount = st.number_input("Invoice Amount ($)", min_value=1.0, value=9500.0, step=100.0)
        currency = st.selectbox("Currency", ["USD", "EUR", "GBP", "INR"])
    with col2:
        supplier_avg_amount_90d = st.number_input("Supplier 90-Day Avg ($)", min_value=1.0, value=1200.0, step=50.0)
        avg_invoice_amount = st.number_input("Historical Avg Invoice ($)", min_value=1.0, value=1200.0, step=50.0)
    with col3:
        payment_terms = st.selectbox("Payment Terms", ["Net 30", "Net 15", "Net 60", "Immediate"])
        invoice_type = st.selectbox("Invoice Type", ["Standard", "PO-Backed", "Recurring", "Expedited"])
    with col4:
        submission_hour = st.slider("Submission Hour (0–23)", min_value=0, max_value=23, value=2)
        supplier_invoice_count_30d = st.number_input("Invoices in Last 30 Days", min_value=0.0, value=14.0, step=1.0)

    st.subheader("2. Supplier Profile & Risk Flags")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        supplier_country = st.selectbox("Supplier Country", ["US", "UK", "DE", "IN", "SG", "CN"])
        supplier_age_days = st.number_input("Supplier Age (Days)", min_value=1, value=45, step=10)
    with c2:
        supplier_risk_score = st.slider("Supplier Risk Score (0–1)", min_value=0.0, max_value=1.0, value=0.82, step=0.01)
        invoice_amount_zscore = st.number_input(
            "Amount Z-Score (Std Devs)",
            value=3.4,
            step=0.1,
            help="Automatically flags spikes above 2.0 standard deviations.",
        )
    with c3:
        duplicate_invoice_flag = int(st.checkbox("Duplicate Invoice Flag", value=True))
        split_invoice_flag = int(st.checkbox("Split Invoice Flag (Threshold Evasion)", value=False))
    with c4:
        blacklisted_flag = int(st.checkbox("Blacklisted Supplier Flag", value=False))
        late_night_submission_flag = int(st.checkbox("Late-Night Submission Flag", value=True))

    submitted = st.form_submit_button("🔍 Audit Procurement Invoice", use_container_width=True)

if submitted:
    payload = {
        "invoice_amount": invoice_amount,
        "currency": currency,
        "payment_terms": payment_terms,
        "invoice_type": invoice_type,
        "submission_hour": submission_hour,
        "supplier_invoice_count_30d": supplier_invoice_count_30d,
        "supplier_avg_amount_90d": supplier_avg_amount_90d,
        "invoice_amount_zscore": invoice_amount_zscore,
        "duplicate_invoice_flag": duplicate_invoice_flag,
        "split_invoice_flag": split_invoice_flag,
        "late_night_submission_flag": late_night_submission_flag,
        "supplier_country": supplier_country,
        "supplier_age_days": supplier_age_days,
        "supplier_risk_score": supplier_risk_score,
        "blacklisted_flag": blacklisted_flag,
        "avg_invoice_amount": avg_invoice_amount,
    }

    with st.spinner("Scoring invoice with XGBoost & checking compliance policies..."):
        try:
            response = requests.post(api_url, json=payload, timeout=60)
            if response.status_code != 200:
                st.error(f"Backend Error ({response.status_code}): {response.text}")
                st.stop()

            data = response.json()
            st.divider()

            if data["is_overcharge"]:
                st.error(f"🚨 **Fraud / Overcharge Flagged!** (Risk Probability: **{data['leak_probability']}%**)")
                col_a, col_b = st.columns([1, 1.4])
                with col_a:
                    st.subheader("📜 Matched Compliance Rule")
                    st.info(data["retrieved_policy"])
                with col_b:
                    st.subheader("✉️ Vendor Dispute & Payment-Hold Notice")
                    st.text_area("Ready to send to vendor billing:", value=data["dispute_email"], height=260)
            else:
                st.success(f"✅ **Clean Invoice — Approved for Payment** (Risk Probability: **{data['leak_probability']}%**)")

        except requests.exceptions.ConnectionError:
            st.error("Could not connect to FastAPI. Make sure Uvicorn or Docker is running on port 8000!")
        except Exception as e:
            st.error(f"Error: {e}")
