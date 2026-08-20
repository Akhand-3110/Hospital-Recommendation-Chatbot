import streamlit as st
import os
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM

CHROMA_PATH = "chroma_db"

st.set_page_config(page_title="Doctor AI", layout="centered")
st.title("🏥 Doctor Recommendation Chatbot")

@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"}
    )

@st.cache_resource
def load_db():
    return Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=load_embeddings()
    )

embeddings = load_embeddings()
db = load_db()
llm = OllamaLLM(model="tinyllama", temperature=0.3)

def format_doctor(context):
    parts = context.split(" is ")
    name = parts[0].strip()
    spec = parts[1].split(" who")[0].strip().capitalize()

    if "OPD timing" in context:
        timing = context.split("OPD timing")[-1].strip()
    else:
        timing = "Timing not available"

    return f"{name} ({spec}) - {timing}"

query = st.text_input("Describe your problem:")

if st.button("Get Recommendation"):
    if len(query.strip()) == 0:
        st.warning("Please enter a valid query.")
    else:
        docs = db.similarity_search(query, k=1)

        if not docs:
            st.error("No suitable doctor found.")
        else:
            context = docs[0].page_content
            doctor_info = format_doctor(context)
            prompt = f"""
User problem: {query}

Doctor: {doctor_info}

Explain in 1-2 lines why this doctor is suitable.
"""

            explanation = llm.invoke(prompt)
            st.success("Recommended Doctor:")
            st.write(doctor_info)

            st.info("Why this doctor?")
            st.write(explanation)