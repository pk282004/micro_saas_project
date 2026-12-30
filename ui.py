import requests
import streamlit as st

st.set_page_config(page_title="Bill Leak Detector", page_icon="💸", layout="centered")

st.title("💸 Smart Bill & Subscription Leak Detector")
st.caption("ML Watchdog (XGBoost) + Policy RAG Agent (LangGraph & Groq)")

with st.form("bill_form"):
    col1, col2 = st.columns(2)
    with col1:
        vendor = st.selectbox("Vendor", ["AWS", "Slack", "HubSpot", "Figma", "Zoom"])
        expected_amount = st.number_input("Expected Monthly Bill ($)", min_value=1.0, value=80.0)
        active_seats = st.number_input("Active Seats", min_value=1, value=10)
    with col2:
        billed_amount = st.number_input("Actual Billed Amount ($)", min_value=1.0, value=135.0)
        days_inactive = st.number_input("Days Since Last Login", min_value=0, value=42)

    submitted = st.form_submit_button("🔍 Audit This Bill", use_container_width=True)

if submitted:
    payload = {
        "vendor": vendor,
        "expected_amount": expected_amount,
        "billed_amount": billed_amount,
        "active_seats": int(active_seats),
        "days_since_last_login": int(days_inactive),
    }

    with st.spinner("Running ML risk check & searching vendor policies..."):
        try:
            response = requests.post("http://localhost:8000/audit-bill", json=payload, timeout=30)

            # Show the exact backend error detail if FastAPI returns 500
            if response.status_code != 200:
                st.error(f"Backend Error ({response.status_code}): {response.text}")
                st.stop()

            data = response.json()

            st.divider()
            if data["is_overcharge"]:
                st.error(f"🚨 **Bill Leak Detected!** (Risk Score: {data['leak_probability']}%)")
                st.subheader("📜 Matched Vendor Policy")
                st.info(data["retrieved_policy"])

                st.subheader("✉️ Ready-to-Send Dispute Email")
                st.text_area("Copy & send to vendor support:", value=data["dispute_email"], height=220)
            else:
                st.success(f"✅ **Normal Bill** — No leak detected (Risk Score: {data['leak_probability']}%)")

        except requests.exceptions.ConnectionError:
            st.error("Could not connect to FastAPI. Make sure Uvicorn is running in Terminal 1!")
        except Exception as e:
            st.error(f"Error: {e}")

