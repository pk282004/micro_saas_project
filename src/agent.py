from typing import TypedDict
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()

with open("policies/saas_rules.txt", "r", encoding="utf-8") as f:
    POLICY_CHUNKS = [p.strip() for p in f.read().split("\n\n") if p.strip()]

vectorizer = TfidfVectorizer()
policy_vectors = vectorizer.fit_transform(POLICY_CHUNKS)

def retrieve_best_policy(query: str) -> str:
    query_vec = vectorizer.transform([query])
    scores = cosine_similarity(query_vec, policy_vectors).flatten()
    best_idx = scores.argmax()
    return POLICY_CHUNKS[best_idx] if scores[best_idx] > 0 else "No specific compliance rule matched."

llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0.2)

class AuditState(TypedDict):
    invoice_amount: float
    supplier_avg_amount_90d: float
    invoice_amount_zscore: float
    duplicate_invoice_flag: int
    split_invoice_flag: int
    blacklisted_flag: int
    supplier_risk_score: float
    retrieved_policy: str
    dispute_email: str

def retrieve_policy_node(state: AuditState) -> dict:
    triggers = []
    if state["duplicate_invoice_flag"] == 1:
        triggers.append("duplicate invoice submission")
    if state["split_invoice_flag"] == 1:
        triggers.append("split invoice threshold evasion")
    if state["blacklisted_flag"] == 1 or state["supplier_risk_score"] > 0.75:
        triggers.append("blacklisted high risk supplier")
    if state["invoice_amount_zscore"] > 2.0:
        triggers.append("price variance zscore spike")
    query = " ".join(triggers) if triggers else "invoice price variance compliance policy"
    return {"retrieved_policy": retrieve_best_policy(query)}

def draft_email_node(state: AuditState) -> dict:
    prompt = ChatPromptTemplate.from_template(
        """You are a sharp procurement finance auditor. Draft a short, firm vendor payment-hold and dispute notice.

Billed Invoice Amount: ${invoice_amount}
Supplier 90-Day Average: ${supplier_avg_amount_90d}
Amount Z-Score: {invoice_amount_zscore}
Duplicate Flag: {duplicate_invoice_flag} | Split Flag: {split_invoice_flag} | Blacklisted Flag: {blacklisted_flag}
Applicable Compliance Policy: {retrieved_policy}

Write only the subject line and email body. Cite the exact policy rule."""
    )
    chain = prompt | llm
    response = chain.invoke(state)
    return {"dispute_email": response.content}

builder = StateGraph(AuditState)
builder.add_node("retrieve_policy", retrieve_policy_node)
builder.add_node("draft_email", draft_email_node)
builder.add_edge(START, "retrieve_policy")
builder.add_edge("retrieve_policy", "draft_email")
builder.add_edge("draft_email", END)

audit_agent = builder.compile()
