# 🧾 Procurement Invoice Fraud & Leak Detector

An end-to-end AI/ML Micro-SaaS application that detects fraudulent or overcharged procurement invoices using **XGBoost** and automatically drafts compliance-backed vendor dispute and payment-hold notices using a **LangGraph + Groq RAG agent**.

---

## 🚀 Live Demo & Repository
* **Live Streamlit App:** [Launch Interactive Dashboard](https://microsaasproject-b3sutgteqquzavwjosgvnd.streamlit.app/)
* **Live FastAPI Backend (Swagger UI):** [Explore `/audit-bill` API on Render](https://micro-saas-project.onrender.com/docs)
* **GitHub Repository:** [pk282004/micro_saas_project]([https://github.com](https://github.com/pk282004/micro_saas_project)

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    subgraph Offline["1. Offline Data & ML Training Pipeline"]
        A[("Relational Parquet Tables<br/>300k Invoices, Suppliers, Features")] --> B["src/data_setup.py<br/>Join & Clean Schema"]
        B --> C[("SQLite: data/expenses.db")]
        C --> D["src/train.py<br/>Scikit-learn Pipeline + XGBoost"]
        D --> E(["models/model.joblib<br/>0.9531 F1 - 0.9630 ROC-AUC"])
    end

    subgraph Live["2. Live Dockerized Inference & RAG Service"]
        F["User via Streamlit: ui.py"] -->|POST /audit-bill| G["FastAPI: src/api.py"]
        E -.->|Load Model| G
        G --> H{"Is Fraud / Overcharge?"}
        H -->|No| I["Approve Invoice for Payment"]
        H -->|Yes| J["LangGraph Node 1:<br/>TF-IDF Policy Retriever"]
        K[("policies/saas_rules.txt<br/>Compliance Clauses")] -.-> J
        J --> L["LangGraph Node 2:<br/>Draft Dispute Notice via Groq"]
        L --> M["Display Risk Score, Policy & Email"]
    end
```

---

## 📊 Model Performance (60,000 Holdout Test Invoices)
Trained on **300,000 merged procurement records** across 16 behavioral, financial, and supplier risk features using a leak-free Scikit-learn `ColumnTransformer` (`SimpleImputer` + `StandardScaler` + `OneHotEncoder`) and class-balanced `XGBClassifier` (`scale_pos_weight`):

| Metric | Score |
| :--- | :--- |
| **Test F1-Score (Fraud Class)** | **0.9531** |
| **Test ROC-AUC** | **0.9630** |
| **Fraud Precision** | **98%** |
| **Fraud Recall** | **93%** |

---

## 🛠️ Tech Stack
* **Data Engineering & Storage:** Python, Pandas, Apache Parquet (`pyarrow`), SQLite, SQL
* **Machine Learning:** Scikit-learn (`Pipeline`, `ColumnTransformer`, `SimpleImputer`), XGBoost (`XGBClassifier`), Joblib
* **GenAI, RAG & Agent Orchestration:** LangGraph, Groq (`openai/gpt-oss-20b`), Scikit-learn TF-IDF Cosine Retriever (`<150 MB` RAM footprint)
* **Backend & Frontend:** FastAPI, Pydantic, Uvicorn, Streamlit
* **DevOps & Cloud Hosting:** Docker, GitHub, Render, Streamlit Community Cloud

---

## 📂 Project Structure

```text
micro_saas_project/
├── data/
│   └── expenses.db          # Merged SQLite billing table (ignored in Git)
├── models/
│   └── model.joblib         # Trained Scikit-learn + XGBoost pipeline
├── policies/
│   └── saas_rules.txt       # Procurement compliance & dispute clauses
├── src/
│   ├── __init__.py
│   ├── data_setup.py        # Merges Parquet tables & loads SQLite
│   ├── train.py             # Trains & evaluates imbalanced XGBoost model
│   ├── agent.py             # TF-IDF policy retriever + LangGraph Groq agent
│   └── api.py               # FastAPI /audit-bill REST endpoint
├── ui.py                    # Streamlit interactive audit dashboard
├── requirements.txt         # Lightweight production dependencies
├── Dockerfile               # Container recipe for cloud deployment
└── README.md
```

---

## ⚙️ Quickstart (Run Locally)

### 1. Clone & Install Dependencies
```bash
git clone https://github.com
cd micro_saas_project
python -m venv .venv
.venv\Scripts\activate      # Windows
pip install -r requirements.txt streamlit requests
```

### 2. Configure Environment Variables
Create a `.env` file in the project root (no quotes around values):
```env
GROQ_API_KEY=your_groq_api_key_here
LANGCHAIN_TRACING_V2=false
```

### 3. Start Backend & Streamlit UI
* **Terminal 1 (FastAPI Backend):**
  ```bash
  uvicorn src.api:app --reload
  ```
* **Terminal 2 (Streamlit Frontend):**
  ```bash
  streamlit run ui.py
  ```

---

## 🐳 Run With Docker
```bash
docker build -t bill-leak-detector .
docker run -p 8000:8000 --env-file .env bill-leak-detector
```
Open `http://localhost:8000/docs` to test the `/audit-bill` endpoint via Swagger UI.

