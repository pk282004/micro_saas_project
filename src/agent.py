import os
from typing import TypedDict
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import TextLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import CharacterTextSplitter
from langgraph.graph import END, START, StateGraph

load_dotenv()



embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

def get_retriever():
    persist_dir = "data/chroma_db"
    if not os.path.exists(persist_dir):
        loader = TextLoader("policies/saas_rules.txt", encoding="utf-8")
        docs = loader.load()
        splitter = CharacterTextSplitter(separator="\n\n", chunk_size=300, chunk_overlap=0)
        chunks = splitter.split_documents(docs)
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=persist_dir,
        )
    else:
        vectorstore = Chroma(
            persist_directory=persist_dir,
            embedding_function=embeddings,
        )
    return vectorstore.as_retriever(search_kwargs={"k": 1})

retriever = get_retriever()
llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0.2)

class AuditState(TypedDict):
    vendor: str
    expected_amount: float
    billed_amount: float
    days_inactive: int
    retrieved_policy: str
    dispute_email: str

def retrieve_policy_node(state: AuditState) -> dict:
    query = f"{state['vendor']} billing overcharge refund inactive seats policy"
    docs = retriever.invoke(query)
    policy_text = docs[0].page_content if docs else "No specific vendor policy found."
    return {"retrieved_policy": policy_text}

def draft_email_node(state: AuditState) -> dict:
    prompt = ChatPromptTemplate.from_template(
        """You are a sharp finance operations assistant. Draft a short, polite, firm refund/credit request email.

Vendor: {vendor}
Expected Bill: ${expected_amount}
Actual Billed Amount: ${billed_amount}
Days Since Last Active Login: {days_inactive}
Applicable Vendor Policy: {retrieved_policy}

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
